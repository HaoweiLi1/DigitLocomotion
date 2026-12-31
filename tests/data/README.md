# Test Fixtures

[← Tests](../README.md)

Inputs that only the tests read. Test-generated arrays and run reports use pytest temporary
directories.

| File | Used for |
| :--- | :--- |
| [fourier-ik-limit.npz](fourier-ik-limit.npz) | Fourier IK joint-limit case of the straight-controller tests |
| [walking-2m.json](walking-2m.json) | Fixed 2.0 m/s ALIP gait |
| [fourier-1p5m.json](fourier-1p5m.json), [fourier-2m.json](fourier-2m.json) | Fixed 1.5 and 2.0 m/s Fourier gaits |
| [fourier-tracking-1p5m.json](fourier-tracking-1p5m.json), [fourier-tracking-2m.json](fourier-tracking-2m.json) | Tracking settings of those Fourier gaits |
| [curriculum-2-2p5m.json](curriculum-2-2p5m.json) | Two-speed PPO curriculum |
