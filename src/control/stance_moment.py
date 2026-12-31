"""Allocate a world-Z moment in Nm using pelvis yaw in rad, yaw rate in rad/s and loads in N."""

import sys

import mujoco
import numpy as np

from src import robot
from src.simulation.mapping import body_id
from src.simulation.contacts import FootContactLoads

# Outward preview (s), onset (rad) and ramp width (rad) of the tracking relief.
RELIEF_PREVIEW_S, RELIEF_START_RAD, RELIEF_SPAN_RAD = .10, .08, .08


def _checked_reserve(reserve: object) -> dict[str, str | float]:
    """Return a validated copy of the development-only reserve settings."""
    if not isinstance(reserve, dict):
        raise ValueError("Expected the stance moment reserve as an object")
    fields = {"preview_s", "start_rad", "full_rad", "moment_nm"}
    allocation = reserve.get("allocation")
    if allocation in ("lever", "blend"):
        fields.add("force_ratio")
    if (allocation not in ("loaded", "opposite", "lever", "blend")
            or set(reserve) != fields | {"allocation"}):
        raise ValueError("Expected a known reserve allocation with exactly its fields")
    for name in fields:
        value = reserve[name]
        if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
            raise ValueError("Expected finite positive numeric reserve values")
    checked = {name: float(reserve[name]) for name in fields}
    if checked["start_rad"] >= checked["full_rad"] or checked.get("force_ratio", 1.) > 1:
        raise ValueError("Expected reserve start_rad < full_rad and force_ratio <= 1")
    return {**checked, "allocation": allocation}


def _checked_shear(shear: object) -> dict[str, float]:
    """Return a validated copy of the development-only shear settings."""
    fields = {"fraction", "preview_s", "start_rad", "full_rad", "force_ratio"}
    if not isinstance(shear, dict) or set(shear) != fields:
        raise ValueError("Expected the stance moment shear as an object with exactly its fields")
    # Every field is at most one, so this range also rejects non-finite values.
    if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in shear.values()):
        raise ValueError("Expected finite numeric shear values between zero and one")
    checked = {name: float(value) for name, value in shear.items()}
    if min(checked["fraction"], checked["preview_s"], checked["force_ratio"]) <= 0:
        raise ValueError("Expected positive shear fraction, preview_s and force_ratio")
    if not checked["start_rad"] < checked["full_rad"] <= .5:
        raise ValueError("Expected shear start_rad < full_rad <= 0.5")
    return checked


class StanceYawMoment:
    """Apply a load-weighted pelvis/foot couple using the relative angular Jacobian."""

    def __init__(self, model, config, speed_m_s):
        fields = {"kp_nm_per_rad", "kd_nm_s_per_rad", "limit_nm", "load_scale_n",
                  "above_speed_m_s"}
        optional = {"reserve", "shear", "relief_fraction"}
        if (set(config) - optional != fields | {"version"}
                or config["version"] != "stance-moment-v1"):
            raise ValueError("Expected the stance-moment-v1 yaw controller fields")
        if len(optional & set(config)) > 1:
            raise ValueError("Expected at most one of the yaw reserve, shear and relief settings")
        values = np.asarray([config[k] for k in sorted(fields)], dtype=float)
        if (not np.isfinite(values).all() or np.min(values) < 0
                or min(config["limit_nm"], config["load_scale_n"]) <= 0):
            raise ValueError("Expected finite nonnegative yaw gains and positive moment/load scales")
        self.config = dict(config)
        if "reserve" in config:
            self.config["reserve"] = _checked_reserve(config["reserve"])
        self.reserve = self.config.get("reserve")
        if "shear" in config:
            self.config["shear"] = _checked_shear(config["shear"])
        self.shear = self.config.get("shear")
        self.relief = config.get("relief_fraction")
        if "relief_fraction" in config and (
                type(self.relief) not in (int, float) or not 0 < self.relief <= 1):
            raise ValueError("Expected a numeric relief_fraction above zero and at most one")
        self.set_gains(config["kd_nm_s_per_rad"], config["limit_nm"])
        self.set_speed(speed_m_s)
        self.model = model
        self.loads = FootContactLoads(model)
        self.feet = [body_id(model, side + "-foot") for side in ("left", "right")]
        self.jacobian = np.zeros((3, model.nv))
        allocation = self.reserve["allocation"] if self.reserve is not None else None
        self.reserve_paths = ("loaded", "lever") if allocation == "blend" else (allocation,)
        self.translation = np.zeros((3, model.nv)) if "lever" in self.reserve_paths else None
        if self.shear is not None:
            self.translation = np.zeros((3, model.nv))
            self.wrench = np.zeros(6)
        self.motor_names = None
        self.reset()

    def set_speed(self, speed_m_s):
        """Enable the moment above the configured forward command, in m/s."""
        self.active = speed_m_s > self.config["above_speed_m_s"]

    def set_gains(self, damping_nm_s_per_rad, limit_nm):
        """Set the yaw-rate gain (Nm s/rad) and the moment bound (Nm) used from the next tick."""
        if not damping_nm_s_per_rad >= 0 or not limit_nm > 0:
            raise ValueError("Expected a nonnegative yaw damping and a positive moment limit")
        self.damping, self.limit = float(damping_nm_s_per_rad), float(limit_nm)

    def reset(self):
        self.last = {}
        self.braking = None

    def _reserve_moment(self, heading_rad: float, yaw_rate_rad_s: float) -> float:
        """Return the signed reserve yaw moment for the previewed heading."""
        reserve = self.reserve
        projected = heading_rad + reserve["preview_s"] * yaw_rate_rad_s
        excess = abs(projected) - reserve["start_rad"]
        if excess <= 0:
            return 0.
        span = reserve["full_rad"] - reserve["start_rad"]
        return float(-np.sign(projected) * reserve["moment_nm"] * min(1., excess / span))

    def _reserve_torque(self, live: mujoco.MjData, foot: int, load_n: float, weight: float,
                        moment_nm: float, path: str) -> np.ndarray:
        """Return the reserve increment of one foot from the filled Jacobian buffers."""
        if path != "lever":
            return weight * moment_nm * (-self.jacobian[2, self.dofs])
        offset = live.xpos[foot, :2] - live.subtree_com[0, :2]
        radius = np.hypot(offset[0], offset[1])
        if radius == 0:
            return np.zeros(len(self.dofs))
        size = min(abs(moment_nm) * weight / radius, self.reserve["force_ratio"] * load_n)
        force = np.sign(moment_nm) * size * np.array([-offset[1], offset[0]]) / radius
        return -self.translation[:2, self.dofs].T @ force

    def _shear_request(self, live: mujoco.MjData, heading_rad: float,
                       yaw_rate_rad_s: float) -> tuple[np.ndarray, float] | None:
        """Return the unscaled hinge torque and yaw moment opposing adverse ground shear."""
        shear = self.shear
        if not heading_rad * yaw_rate_rad_s > 0:
            return None
        projected = abs(heading_rad + shear["preview_s"] * yaw_rate_rad_s)
        span = shear["full_rad"] - shear["start_rad"]
        ramp = min(1., max(0., (projected - shear["start_rad"]) / span))
        if ramp <= 0:
            return None
        # Euler retains contacts, COM and Jacobian inputs from the same solved pose.
        com = live.subtree_com[0]
        net_nm = adverse_nm = 0.
        adverse = []
        for index, contact in enumerate(live.contact):
            first = int(self.model.geom_bodyid[contact.geom1])
            second = int(self.model.geom_bodyid[contact.geom2])
            if (first == 0) == (second == 0) or contact.efc_address < 0:
                continue
            body = first or second
            if self.loads.side_by_body[body] < 0:
                continue
            mujoco.mj_contactForce(self.model, live, index, self.wrench)
            if not np.isfinite(self.wrench).all():
                raise FloatingPointError("Non-finite contact force")
            normal = float(self.wrench[0])
            if normal <= 0:
                continue
            # Contact frame rows are world axes and the solved wrench acts on geom2.
            sign = 1. if first == 0 else -1.
            force, couple = sign * self.wrench.reshape(2, 3) @ contact.frame.reshape(3, 3)
            x, y, _ = contact.pos - com
            net_nm += float(couple[2] + x * force[1] - y * force[0])
            radius = float(np.hypot(x, y))
            if radius == 0:
                continue
            tangent = np.array([-y, x]) / radius
            component = float(force[:2] @ tangent)
            if heading_rad * component > 0:
                adverse_nm += radius * abs(component)
                adverse.append((contact.pos, body, radius, tangent, component, normal))
        if adverse_nm == 0 or heading_rad * net_nm <= 0:
            return None
        gain = shear["fraction"] * ramp * min(1., abs(net_nm) / adverse_nm)
        correction = np.zeros(len(self.dofs))
        moment_nm = 0.
        for point, body, radius, tangent, component, normal in adverse:
            size = min(gain * abs(component), shear["force_ratio"] * normal)
            change = -float(np.sign(component)) * size
            mujoco.mj_jac(self.model, live, self.translation, None, point, body)
            correction -= self.translation[:2, self.dofs].T @ (change * tangent)
            moment_nm += radius * change
        return correction, moment_nm

    def update(self, live, torque, names, caps, heading_rad, yaw_rate_rad_s, stance=None):
        if not self.active:
            return torque
        if tuple(names) != self.motor_names:
            columns = [i for i, name in enumerate(names) if name.split("-", 1)[-1] in
                       ("hip-roll", "hip-yaw", "hip-pitch", "knee")]
            aids = [robot.digit_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, names[i])
                    for i in columns]
            if len(columns) != 8 or min(aids) < 0:
                raise ValueError("Stance moment requires the eight direct proximal leg hinges")
            self.columns = np.asarray(columns)
            self.hip_yaw = [k for k, i in enumerate(columns) if names[i].endswith("-hip-yaw")]
            self.dofs = self.model.jnt_dofadr[self.model.actuator_trnid[aids, 0]]
            self.motor_names = tuple(names)
        loads = self.loads.read(self.model, live)
        total = loads.sum()
        c = self.config
        damping, limit = self.damping, self.limit
        brake = self.braking
        if brake is not None and heading_rad * yaw_rate_rad_s > 0:
            # Brake outward motion before the projected error exhausts the yaw margin.
            projected = abs(heading_rad + brake["yaw_preview_s"] * yaw_rate_rad_s)
            span = brake["brake_full_rad"] - brake["brake_start_rad"]
            weight = min(1., max(0., (projected - brake["brake_start_rad"]) / span))
            damping += weight * brake["brake_damping_nm_s_per_rad"]
            limit += weight * (brake["brake_limit_nm"] - limit)
        moment = np.clip(-c["kp_nm_per_rad"] * heading_rad - damping * yaw_rate_rad_s,
                         -limit, limit)
        self.last = dict(requested_moment_nm=float(moment), left_load_n=float(loads[0]),
                         right_load_n=float(loads[1]), torque_limit_events=0)
        reserve_moment = 0.
        if self.reserve is not None:
            reserve_moment = self._reserve_moment(heading_rad, yaw_rate_rad_s)
            self.last.update(reserve_nm=reserve_moment, reserve_peak_nm=0., reserve_clips=0)
        if self.shear is not None:
            self.last.update(shear_peak_nm=0., shear_requested_nm=0., shear_scale=1.)
        if self.relief is not None:
            self.last["relief_peak_nm"] = 0.
        if total == 0:
            return torque
        change = np.zeros(len(self.columns))
        weights = loads / max(total, c["load_scale_n"])
        shares = (0., 0.)
        if reserve_moment:
            shares = weights[::-1] if self.reserve["allocation"] == "opposite" else weights
            extras = np.zeros((len(self.reserve_paths), len(self.columns)))
        for foot, load, weight, share in zip(self.feet, loads, weights, shares):
            if weight > 0 or share > 0:
                jacp = self.translation if reserve_moment else None
                mujoco.mj_jacBody(self.model, live, jacp, self.jacobian, foot)
            if weight > 0:
                # The pelvis angular Jacobian is zero in all eight leg columns.
                change += weight * moment * (-self.jacobian[2, self.dofs])
            if share > 0:
                for extra, path in zip(extras, self.reserve_paths):
                    extra += self._reserve_torque(live, foot, load, share, reserve_moment, path)
        applied = torque.copy()
        raw = torque[self.columns] + change
        limits = caps[self.columns]
        applied[self.columns] = np.clip(raw, -limits, limits)
        self.last["torque_limit_events"] = int(np.count_nonzero(abs(raw) > limits))
        if self.relief is not None and heading_rad * yaw_rate_rad_s > 0:
            projected = abs(heading_rad + RELIEF_PREVIEW_S * yaw_rate_rad_s)
            ramp = min(1., max(0., (projected - RELIEF_START_RAD) / RELIEF_SPAN_RAD))
            hips, motors = self.hip_yaw, self.columns[self.hip_yaw]
            tracking, yaw = torque[motors], change[hips]
            size = np.minimum(abs(tracking), self.relief * ramp * abs(yaw))
            # Cancel only tracking torque that opposes the yaw contribution, before clipping.
            relief = np.where(yaw * tracking < 0, np.sign(yaw) * size, 0.)
            parent = applied[motors]
            applied[motors] = np.clip(raw[hips] + relief, -limits[hips], limits[hips])
            self.last["relief_peak_nm"] = float(abs(applied[motors] - parent).max())
        if reserve_moment:
            parent = applied[self.columns]
            raw = parent + extras
            # Clip each full-moment path before averaging; keep a single path exactly.
            clipped = np.clip(raw, -limits, limits)
            applied[self.columns] = clipped[0] if len(clipped) == 1 else clipped.mean(axis=0)
            increment = applied[self.columns] - parent
            self.last.update(reserve_peak_nm=float(abs(increment).max()),
                             reserve_clips=int(np.count_nonzero((abs(raw) > limits).any(axis=0))))
        if self.shear is not None:
            request = self._shear_request(live, heading_rad, yaw_rate_rad_s)
            if request is not None:
                correction, moment_nm = request
                parent = applied[self.columns]
                # One multiplier keeps the correction direction within every drive's headroom.
                room = np.where(correction > 0, limits - parent, limits + parent)
                over = abs(correction) > room
                scale = float((room[over] / abs(correction[over])).min()) if over.any() else 1.
                applied[self.columns] = np.clip(parent + scale * correction, -limits, limits)
                increment = applied[self.columns] - parent
                self.last.update(shear_peak_nm=float(abs(increment).max()),
                                 shear_requested_nm=float(scale * moment_nm), shear_scale=scale)
        return applied
