# Examples

Each example is a folder with a script and a README that explains the part
and the results to expect. Run a script from the repository root; its
outputs (JSON, STL, plots) go to an `out/` folder beside it, which git
ignores.

| Example | What it shows |
|---|---|
| [bracket](bracket/) | Parametric design: size six dimensions of a drawn bracket for least mass under stress and deflection limits |
| [bracket_generative](bracket_generative/) | Generative design: the same bracket from bolt holes, a load pad and a keep-out alone |
| [motor_mount](motor_mount/) | Load cases: a vehicle motor mount generated for four load cases at once (g-loads and a torque at the motor's centre of mass), against one designed for gravity alone |
| [custom_physics](custom_physics/) | A physics of your own: electrical conduction added from outside jig, and a busbar sized for voltage drop and stress |
| [cooled_nozzle](cooled_nozzle/) | Flow models: a small thrust chamber whose bore and bell follow from its thrust, with gas, wall, water channels and thermal stress solved together, sized for least mass |

To add an example, make `examples/<name>/` with `<name>.py` and a
`README.md` covering what it shows, how to run it, what it writes, and its
results. Default its outputs to `out/` beside the script.
