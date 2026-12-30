- Nine readings were written down before any value was computed, including 3, 5 and 7:
  check 1 uses BSES's lowest level on the task; if candidates tie for the lowest regret, the highest fidelity that any of them reached counts; stored BoLT values are asked for again.
  The others fix the draw, the running index, crossing trainings, undefined values, and fidelities as a share of the maximum (used in this report).
- Added to the text: up to 200 stored BoLT values per task were asked for again in the container of the new ones; counts of regrets above 1, of ties, and of the returned values.
- `pytest -q` alone runs only `tests/` (pyproject.toml, not changed). The new tests are run with `pytest -q tests post_hoc/short_trainings/tests`.
- Before the launch one old test failed once, while six test processes ran at the same time: `tests/test_servers.py::test_protocol_roundtrip_and_errors`. It expects the last error
  line of a server that dies; under load the client saw the end of the server's output before its other thread had read that line. Nothing was changed.
