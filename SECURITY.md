# Security policy

## Supported versions

Security fixes target the latest release and the `main` branch. Older experimental commits
are not maintained as supported versions.

## Reporting a vulnerability

Please use GitHub's **Report a vulnerability** private advisory flow when it is enabled for
the repository. Do not open a public issue for a vulnerability that exposes credentials,
arbitrary code execution, unsafe file access, or private media.

Include the affected command or surface, reproduction steps, impact, and whether the issue
requires a non-default host binding or Gradio sharing. Avoid attaching sensitive images,
tokens, or machine logs unless the private report specifically requires them.

## Operational scope

This is experimental local inference software, not a hardened hosted service. Treat model
files, uploaded media, prompts, and generated reports as untrusted input. Keep Ollama and
Gradio bound to localhost unless remote access is deliberate and separately secured.
