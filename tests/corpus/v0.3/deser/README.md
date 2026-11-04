# deser-scan corpus (v0.3)

TP/FP gauntlet for `weightprobe deser-scan` — the agent-artifact deserialization gate
(Trusted-Config Fallacy class, SkillShell 2026).

## Discipline
Every `malicious/` file is a **reconstruction modeled on PUBLIC source / advisories**, not a
real exploit artifact. Payloads are inert (a dotted name like `posix.system`, an eval-marker
string, or a base64 of `pickle.dumps({'pwn':1})`). No live exploit, no attacker code.

## malicious/ (must all FLAG at MEDIUM floor)
- `haystack_snapshot_rce.json` — SS-006: `pipeline_state.inputs` deser value `{"type":"posix.system"}`.
- `crewai_tooltype_rce.json` — SS-003: `tool_type: "subprocess.Popen"`.
- `metagpt_message_rce.json` — SS-008 / CVE-2026-10566: `{"class":"system","module":"os"}`.
- `metagpt_eval_marker.json` — SS-008: `actionoutput_str_to_mapping` eval-marker strings.
- `jsonpickle_reduce.json` — `py/object` + `py/reduce` object-reconstruction gadget.
- `embedded_pickle.json` — base64 of a pickle stream smuggled in a JSON state field.
- `yaml_pipeline_rce.yml` — Haystack `Pipeline.loads` YAML with `type: nt.system` (YAML/raw path).

## benign/ (must all be CLEAN at MEDIUM floor — FP guard)
- `haystack_snapshot_clean.json` — real-shaped snapshot, all `type` refs root `haystack.*`/`datetime.*`.
- `crewai_crew_clean.json` — `tool_type: crewai_tools.SerperDevTool`.
- `metagpt_team_clean.json` — roles/actions rooted `metagpt.*`.
- `generic_state_clean.json` — `datetime`/`uuid`/`decimal` value types.

The clean files are full of *legitimate* class-from-string refs (the normal case) — they
exercise the SAFE_MODULE_ROOTS allow-list that keeps the FP rate at 0.
