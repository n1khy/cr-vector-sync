# cr-vector-sync

Experimental vector-search and operation-log components in TypeScript. This is **not a production-ready database**. Do not rely on it for durable storage, security-sensitive synchronization, or recovery of important data.

## Quick start

```ts
import { LocalVectorDB } from 'cr-vector-sync';

const db = new LocalVectorDB({ name: 'example', dim: 2 });
await db.init();
await db.insert('example', [1, 0], { category: 'notes' });
const results = await db.search([1, 0], 5, { metric: 'cosine', filter: { category: 'notes' } });
```

## Exported API

All public symbols are re-exported from `src/index.ts`:

- **Database:** `LocalVectorDB`, `VectorDBConfig`
- **Operation log & vector clocks:** `CRDTLog`, `CRDTLogSnapshot`, `Operation`, `VectorClock`, `CausalRelation`, `compareVectorClocks`, `mergeVectorClocks`
- **Compute:** `WebGPUCompute` (WebGPU shader when available, CPU fallback otherwise)
- **OPFS helper:** `OPFSSync`
- **Sync adapter:** `BroadcastChannelSync`, `SyncAdapter`
- **Filtering:** `matchesFilter`, `deduplicateVectors`, `FilterExpression`
- **Math:** `euclideanDistance`, `dotProduct`, `manhattanDistance`, `chebyshevDistance`, `cosineDistance`, `areVectorsEqual`, `normalizeL2`
- **Standalone helpers:** `HNSWGraph`, `HNSWNode`, `quantizeInt8`, `dequantizeInt8`, `QuantizedVector`
- **Types:** `VectorDistanceMetric`, `VectorRecord`, `SearchOptions`, `SimilarityResult`

## Limitations

- `LocalVectorDB` keeps records in an in-memory operation log and filters metadata after scoring. It does not treat the OPFS file as an authoritative database.
- `OPFSSync` writes raw vector bytes only — it does **not** persist record IDs, metadata, or the operation log, and `init()` does not restore prior state. Failed writes may return `false` silently.
- `CRDTLog` orders operations deterministically and retains deletion tombstones during compaction. It does not provide authenticated peers, durable sync, causal-stability tracking, or safe tombstone garbage collection.
- `BroadcastChannelSync` only communicates across same-origin browser contexts.
- `HNSWGraph` (multi-layer HNSW graph with greedy upper-layer descent and ef-bounded layer-0 beam search) and scalar quantization helpers are standalone utilities and are not integrated into `LocalVectorDB.search`.

## Development

```bash
npm install
npm run build
npm test
```

[Apache License 2.0](LICENSE).
