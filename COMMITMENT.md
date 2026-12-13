# Commitments (version 1.1.0, 13 December 2026)

This version deposits two SHA-256 commitments to material that is not published yet. Each hash
below is the SHA-256 of a manifest: a text file with one line per file, `<sha256>  <path>`, sorted
by path, as `sha256sum` writes it. Both manifests list files at commit
`23f2c86f2512c503f644a76aaaf12a56e1d1d67c` of the authors' private repository.

When the material is released, with its manifest, anyone can check that every file matches its
line (`sha256sum -c MANIFEST`) and that the manifest matches the hash here (`sha256sum MANIFEST`),
and so that the material existed, unchanged, when this version was deposited. Nothing else about
it is disclosed here.

| | Topic | SHA-256 of the manifest | Files |
| :---: | :--- | :--- | ---: |
| 1 | Upper bounds for $z(m,n;3,3)$ with 13 to 18 rows: the statements, certificates, checkers and logs | `0943ec3252e49864cb8eba885822eb632c26cc42794bbf2abda4b4c7ee2b4889` | 169 |
| 2 | Integer-refereed results from one run on IBM quantum hardware, 13 December 2026: the result files, the referee reports and seals, and the forecast sealed before the run | `264715f09b9b2480d4ba5af02e002825deda17a6150b2ae4ae863561373b8872` | 65 |

The first will be released after outside review.
