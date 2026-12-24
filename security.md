This project voluntarily documents its security practices.
This information is provided “as is”, without warranties or guarantees. See the project’s license for more details.
The maintainers and contributors:
- have no obligations under the EU CRA,
- are not Manufacturers, Importers, or Economic Operators,
- assume no financial, contractual, or legal liability,
- and do not provide CRA compliance assurances.
Anyone incorporating this software into commercial products remains solely responsible for such products, including regulatory compliance, risk assessment, and vulnerability management.

For OWASP vulnerability reporting, use the VDP, or the project’s documented private channel. Do not open a public GitHub issue, post on Slack, or discuss the finding on social media while it is still unfixed.
Complete vulnerability reporting can be found at: https://owasp.org/security


## weightprobe reporting details


weightprobe is used as a gate in front of model pipelines, so two kinds of
problem count as security issues:

1. **A vulnerability in weightprobe itself.** For example: code execution,
   resource exhaustion or a crash when weightprobe reads a crafted artifact;
   a check that *fails open*, reporting a clean result when it could not
   actually read or parse its input; or a weakness in `sign` /
   `verify-signed` that lets a tampered artifact verify as valid.
2. **A detection bypass.** A crafted artifact that a mode is documented to
   catch, but which passes. Because people rely on weightprobe's verdicts, a
   working bypass is a security report even if no code is broken.

Blind spots that are already documented, in a module docstring or the
[H5\* report](tests/corpus/v0.3/h5_adversarial/H5_REPORT.md), are not new
reports. You are welcome to discuss them in a public issue.

## Supported versions

| Version | Supported |
|---|---|
| 0.5.x | Yes |
| 0.4.x and earlier | No. Upgrade to 0.5.x. Nothing 0.4.x users rely on breaks, and 0.3.x and earlier have defects in signing coverage, the structural hash and safetensors header handling |

## Reporting a vulnerability

**Do not open a public issue, pull request or discussion.**

Report privately by either of:

- GitHub's private vulnerability reporting: the **Report a vulnerability**
  button on this repository's **Security** tab.
- Email to **bodhisattva.das@owasp.org**, with `weightprobe security`
  in the subject.

Please include:

- the weightprobe version (`pip show weightprobe`), Python version and OS;
- the mode and exact command you ran, and the output you got;
- what you expected instead;
- a minimal reproducer.

**Keep reproducers inert.** Send the smallest artifact that shows the
problem, with a harmless payload such as an `echo` of a marker string in place
of real code execution, and reserved domains such as `example.com` in place of
real endpoints. Do not send live malware, working exfiltration endpoints, real
credentials, or model weights that carry a working backdoor. If a bypass only
reproduces with such an artifact, describe how to build it instead of sending
it.

## What to expect

- An acknowledgement within 7 days.
- An initial assessment, including whether we consider it in scope, within
  14 days.
- A fix, or a documented mitigation, as fast as the issue allows. We aim to
  publish within 90 days of the report and will agree any change to that
  timeline with you.

Fixes ship in a patch release with a test that reproduces the issue. With
your permission we credit you in [CHANGELOG.md](CHANGELOG.md) and the
release notes. A bypass we cannot fix promptly is documented as a known
blind spot, with a test that pins it, so users know about it.

## Safe harbour

Research on your own copies of weightprobe and on artifacts you are entitled
to use is welcome. Please do not test against systems or model repositories
that you do not own or have permission to test.
