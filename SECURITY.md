# Security policy

## Supported versions

Only the latest release and `main` get fixes. The `v2` branch is in development and has no release yet. Reports about it are
welcome too.

## Reporting a vulnerability

**Please don't open a public issue for a security vulnerability.**

Report it through GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability):
on the repository's **Security** tab, choose **Report a vulnerability**. Only the maintainers can see the report.

Please include:

- the version or commit, and whether it is v1 (`main`) or v2,
- the crate and the Cargo features,
- the target, for example `x86_64-unknown-linux-gnu`,
- the smallest input that shows the problem, and
- what somebody could do with it.

You should get an answer within a week. We'll agree on when to publish it with you, and name you in the advisory unless
you'd rather not be.

## What counts

- **A file that does harm:** a log, a config file or a map that makes the program run code, write where it shouldn't, or read
  memory that isn't its own. HDF5 and netCDF files are read by C libraries that are built into v1, so an advisory for one of
  those counts as well.
- **A panic in library code** is always a bug. Report it privately if input from outside can cause it, and with a normal
  issue otherwise.
- **A wrong navigation result** is a normal bug. Please open an issue for it.
