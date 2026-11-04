# Person 2 results: frozen v2

Both original result ZIPs are committed as regular Git files. Clone or pull the `ablation` branch; Git LFS is not required for these two archives.

```bash
cd ablation/results
sha256sum -c SHA256SUMS
```

On macOS use `shasum -a 256 -c SHA256SUMS`.

| Archive | Variant | Completion |
|---|---|---|
| `result_a1_no_cross.zip` | A1, cross-attention disabled | 5 folds, 218 unique held-out graphs |
| `result_a2_no_se.zip` | A2, SE disabled | 5 folds, 218 unique held-out graphs |

Source hash: `b15b0032af61f9315d94f55bdb10a2b218f3e8c982495aaa77a1ae91c0bdb0e3` (frozen v2). Account: `vanthang001`.

Local validation on 2026-11-05 passed: archive checksums, ZIP integrity, every internal manifest entry (size and SHA-256), packaged source and manifest identities, intended preset differences, all five done-fold records, 218 non-overlapping held-out graphs, and matching best/last-epoch graph sets. Source bytes match the frozen-v2 implementation. A1's checksum also matches the cluster packaging output supplied by P2; the separate cluster checksum confirmation for A2 has not been recorded.

Person 1: verify these checksums after pulling, then include these archives with the matching frozen-v2 A0/P3 results in the common analysis. Receipt/acceptance by Person 1 and the comparative analysis are still pending. Preserve these ZIPs without repackaging, and retain cluster checkpoints/resume states until the team confirms completion. No ablation effect is inferred here.
