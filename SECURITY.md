# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability (for example, an out-of-bounds memory read when opening a malformed `.prodb` file or parsing a crafted SDF/MOL2 file), please report it privately via GitHub Security Advisories rather than opening a public issue.

We treat untrusted binary `.prodb` validation carefully—`ProdbStore::open` validates magic bytes, format version, and section bounds before creating zero-copy slices—and will respond to reports promptly.
