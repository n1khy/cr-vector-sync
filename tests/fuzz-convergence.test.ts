import { describe, expect, it } from 'vitest';
import { CRDTLog, compareVectorClocks, Operation } from '../src/crdt.js';
import { HNSWGraph } from '../src/hnsw.js';
import { cosineDistance, dotProduct, euclideanDistance } from '../src/math.js';
import type { VectorDistanceMetric } from '../src/types.js';

function makeSeededRng(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function shuffle<T>(arr: T[], rng: () => number): T[] {
  const out = [...arr];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

function randomVector(dim: number, rng: () => number, normalizeVec = false): number[] {
  const vec = Array.from({ length: dim }, () => rng() * 2 - 1);
  if (!normalizeVec) return vec;
  const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0)) || 1;
  return vec.map(v => v / norm);
}

function cloneOp(op: Operation): Operation {
  return {
    ...op,
    vector: [...op.vector],
    metadata: { ...op.metadata }
  };
}

function canonicalState(log: CRDTLog) {
  return log
    .getState()
    .map(op => ({
      id: op.id,
      vector: op.vector,
      metadata: op.metadata,
      clock: op.clock,
      timestamp: op.timestamp,
      author: op.author,
      deleted: Boolean(op.deleted)
    }))
    .sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
}

function bruteForceScore(metric: VectorDistanceMetric, query: number[], vec: number[]): number {
  switch (metric) {
    case 'cosine':
      return 1 - cosineDistance(query, vec);
    case 'euclidean':
      return -euclideanDistance(query, vec);
    case 'dot_product':
    default:
      return dotProduct(query, vec);
  }
}

describe('Multi-replica CRDT convergence fuzzing', () => {
  it('converges 3 replicas across 360+ seeded random ops, shuffled/duplicated delivery, and mid-run snapshots', () => {
    const seeds = [1337, 4242, 99999];

    for (const seed of seeds) {
      const rng = makeSeededRng(seed);
      const dim = 6;
      const keySpace = 40;
      const opsPerRound = 120; // 3 replicas * 120 = 360 ops minimum

      const replicas = ['replica-A', 'replica-B', 'replica-C'].map(id => {
        const log = new CRDTLog();
        log.localId = id;
        return log;
      });

      const inFlightOps: Operation[] = [];

      for (let step = 0; step < opsPerRound; step++) {
        for (let r = 0; r < replicas.length; r++) {
          const replica = replicas[r];
          const docId = `doc-${Math.floor(rng() * keySpace)}`;
          const action = rng();

          let op: Operation;
          if (action < 0.72) {
            // Insert or update
            op = replica.append({
              id: docId,
              vector: randomVector(dim, rng),
              metadata: { step, replica: r, tag: `t-${Math.floor(rng() * 5)}` }
            });
          } else {
            // Delete tombstone
            op = replica.delete(docId);
          }

          // Always enqueue the op, and frequently enqueue duplicates to stress idempotency
          inFlightOps.push(cloneOp(op));
          if (rng() < 0.35) {
            inFlightOps.push(cloneOp(op));
          }
          if (rng() < 0.1) {
            inFlightOps.push(cloneOp(op));
          }
        }

        // Mid-run partial gossip with shuffled, duplicated batches
        if ((step + 1) % 25 === 0) {
          for (const replica of replicas) {
            const batch = shuffle(inFlightOps, rng).slice(0, Math.min(40, inFlightOps.length));
            replica.merge(batch);
          }
        }

        // Mid-run snapshot serialize / deserialize round-trip
        if (step === 40 || step === 85) {
          for (let r = 0; r < replicas.length; r++) {
            const serialized = replicas[r].serialize();
            const restored = CRDTLog.deserialize(serialized);
            expect(restored.localId).toBe(replicas[r].localId);
            expect(restored.logicalClock).toBe(replicas[r].logicalClock);
            expect(compareVectorClocks(restored.getVectorClock(), replicas[r].getVectorClock())).toBe('EQUALS');
            expect(canonicalState(restored)).toEqual(canonicalState(replicas[r]));
            replicas[r] = restored;
          }
        }
      }

      // Final full delivery: each replica receives the entire history in a DIFFERENT shuffled order
      // with extra duplicates appended (testing commutativity, associativity, idempotency).
      const duplicatedAll = [...inFlightOps, ...inFlightOps.slice(0, 50).map(cloneOp)];
      for (const replica of replicas) {
        const shuffledStream = shuffle(duplicatedAll, rng);
        // Deliver in arbitrary chunks to test associativity: merge(A U B) == merge(A) then merge(B)
        let idx = 0;
        while (idx < shuffledStream.length) {
          const chunkSize = 1 + Math.floor(rng() * 35);
          replica.merge(shuffledStream.slice(idx, idx + chunkSize));
          idx += chunkSize;
        }
      }

      // Second idempotency pass: re-merge each replica's full log into the others
      const snapLogs = replicas.map(r => r.log.map(cloneOp));
      for (let i = 0; i < replicas.length; i++) {
        const beforeCount = replicas[i].log.length;
        replicas[i].merge(snapLogs[(i + 1) % replicas.length]);
        replicas[i].merge(snapLogs[(i + 2) % replicas.length]);
        expect(replicas[i].log.length).toBe(beforeCount);
      }

      // All 3 replicas MUST converge to the exact same live state, vector values, and vector clocks
      const refState = canonicalState(replicas[0]);
      const refClock = replicas[0].getVectorClock();
      const refRawOrder = replicas[0].getState();

      for (let i = 1; i < replicas.length; i++) {
        expect(canonicalState(replicas[i])).toEqual(refState);
        expect(replicas[i].getState()).toEqual(refRawOrder);
        expect(compareVectorClocks(replicas[i].getVectorClock(), refClock)).toBe('EQUALS');
        expect(replicas[i].log.length).toBe(replicas[0].log.length);
      }

      // Verify post-convergence snapshot round-trip preserves exact serialized output
      expect(CRDTLog.deserialize(replicas[0].serialize()).serialize()).toBe(replicas[0].serialize());
    }
  });
});

describe('Differential HNSW fuzzing vs brute force', () => {
  const metrics: VectorDistanceMetric[] = ['dot_product', 'cosine', 'euclidean'];

  for (const metric of metrics) {
    it(`preserves has(id), excludes deleted IDs, and maintains strong Recall@5 under random churn (${metric})`, async () => {
      const rng = makeSeededRng(metric === 'dot_product' ? 101 : metric === 'cosine' ? 202 : 303);
      const dim = 8;
      const keySpace = 120;
      const totalOps = 350;
      const topK = 5;
      const normalizeVec = metric === 'dot_product';

      const graph = new HNSWGraph(12, 64, metric);
      const oracle = new Map<string, number[]>();
      const deletedIds = new Set<string>();

      for (let step = 0; step < totalOps; step++) {
        const id = `item-${Math.floor(rng() * keySpace)}`;
        const roll = rng();

        if (roll < 0.72) {
          // Insert or overwrite
          const vec = randomVector(dim, rng, normalizeVec);
          await graph.insert(id, vec);
          // Store Float32-rounded values to match HNSW internal Float32Array precision
          oracle.set(id, Array.from(new Float32Array(vec)));
          deletedIds.delete(id);
        } else {
          // Delete
          const existed = oracle.delete(id);
          const graphDeleted = graph.delete(id);
          expect(graphDeleted).toBe(existed);
          if (existed) {
            deletedIds.add(id);
          }
        }

        // Periodic invariant checks mid-churn
        if ((step + 1) % 50 === 0) {
          for (let k = 0; k < keySpace; k++) {
            const key = `item-${k}`;
            expect(graph.has(key)).toBe(oracle.has(key));
          }
        }
      }

      // Final full has(id) equivalence
      for (let k = 0; k < keySpace; k++) {
        const key = `item-${k}`;
        expect(graph.has(key)).toBe(oracle.has(key));
      }

      // Differential Recall@5 and deletion-safety checks across 25 queries
      const numQueries = 25;
      let totalRecall = 0;
      const liveEntries = Array.from(oracle.entries());
      expect(liveEntries.length).toBeGreaterThanOrEqual(topK);

      for (let q = 0; q < numQueries; q++) {
        const query = randomVector(dim, rng, normalizeVec);
        const queryF32 = Array.from(new Float32Array(query));

        const brute = liveEntries
          .map(([id, vec]) => ({ id, score: bruteForceScore(metric, queryF32, vec) }))
          .sort((a, b) => b.score - a.score)
          .slice(0, topK);

        const approx = await graph.search(query, topK, 64);

        expect(approx.length).toBe(topK);

        // No deleted IDs, no duplicates, descending score order
        const seen = new Set<string>();
        for (let i = 0; i < approx.length; i++) {
          const item = approx[i];
          expect(deletedIds.has(item.id)).toBe(false);
          expect(oracle.has(item.id)).toBe(true);
          expect(seen.has(item.id)).toBe(false);
          seen.add(item.id);
          if (i > 0) {
            expect(approx[i - 1].score).toBeGreaterThanOrEqual(item.score);
          }
        }

        const bruteSet = new Set(brute.map(r => r.id));
        const hits = approx.filter(r => bruteSet.has(r.id)).length;
        totalRecall += hits / topK;
      }

      const avgRecall = totalRecall / numQueries;
      expect(avgRecall).toBeGreaterThanOrEqual(0.85);
    });
  }
});
