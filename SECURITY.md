# Security Policy

LiveTrial is local desktop tooling. It serves a dashboard on localhost by
default and can expose it on the LAN with `--lan`.

## Supported Versions

Security fixes are handled on the default branch until versioned releases are
introduced.

## Reporting A Vulnerability

Open a private security advisory on GitHub if the repository is public and the
issue could expose local files, run commands, or leak private recordings.

Please include:

- Operating system and Python version.
- The command used to start LiveTrial.
- Whether `--lan` was enabled.
- Any relevant request path or log output.

Do not attach private recordings unless they are needed to reproduce the issue
and you are comfortable sharing them with maintainers.
