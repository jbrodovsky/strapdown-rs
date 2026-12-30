# Security policy

## Supported versions

Only the latest release and `main` get fixes. There is no release yet, and reports about `main` are welcome. Version 1, which is
in `attic/` and on crates.io as `strapdown-core`, `strapdown-sim`, `strapdown-geonav` and `strapdown-rs`, gets none.

## Reporting a vulnerability

**Please don't open a public issue for a security vulnerability.**

Report it through GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability):
on the repository's **Security** tab, choose **Report a vulnerability**. Only the maintainers can see the report.

Please include:

- the version or commit,
- the crate and the Cargo features,
- the target, for example `x86_64-unknown-linux-gnu`,
- the smallest input that shows the problem, and
- what somebody could do with it.

You should get an answer within a week. We'll agree on when to publish it with you, and name you in the advisory unless
you'd rather not be.

## What counts

- **A file that does harm:** a log, a recording or a config file that makes the program run code, write where it shouldn't, or
  read memory that isn't its own.
- **A panic in library code** is always a bug. Report it privately if input from outside can cause it, and with a normal
  issue otherwise.
- **A wrong navigation result** is a normal bug. Please open an issue for it.
