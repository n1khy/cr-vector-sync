import { describe, it, expect } from 'vitest';
import { HNSWGraph } from '../src/hnsw.js';
import { dotProduct } from '../src/math.js';

function makeSeededRng(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function normalize(vec: number[]): number[] {
  const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0)) || 1;
  return vec.map(v => v / norm);
}

describe('HNSWGraph', () => {
  it('inserts nodes and retrieves nearest neighbors', async () => {
    const graph = new HNSWGraph(8, 32);
    await graph.insert('doc1', [1, 0, 0]);
    await graph.insert('doc2', [0, 1, 0]);
    await graph.insert('doc3', [0.9, 0.1, 0]);

    const res = await graph.search([1, 0, 0], 2);
    expect(res.length).toBe(2);
    expect(res[0].id).toBe('doc1');
    expect(res[1].id).toBe('doc3');
  });

  it('returns empty array for empty graph or non-positive topK', async () => {
    const graph = new HNSWGraph(8, 32);
    expect(await graph.search([1, 0, 0], 5)).toEqual([]);
    await graph.insert('doc1', [1, 0, 0]);
    expect(await graph.search([1, 0, 0], 0)).toEqual([]);
  });

  it('builds linked multi-layer graph with high recall and sorted scores on 250 vectors', async () => {
    const rng = makeSeededRng(42);
    const dim = 8;
    const count = 250;
    const vectors: { id: string; vector: number[] }[] = [];
    const graph = new HNSWGraph(12, 64);

    for (let i = 0; i < count; i++) {
      const vec = normalize(Array.from({ length: dim }, () => rng() * 2 - 1));
      const id = `vec-${i}`;
      vectors.push({ id, vector: vec });
      await graph.insert(id, vec);
    }

    // Verify graph is actually linked on layer 0
    let linkedNodes = 0;
    for (const node of graph.nodes.values()) {
      if ((node.neighbors.get(0)?.size ?? 0) > 0) linkedNodes++;
    }
    expect(linkedNodes).toBe(count);

    // Check recall@10 and strict descending ordering across 10 queries
    const topK = 10;
    let totalRecall = 0;
    const numQueries = 10;

    for (let q = 0; q < numQueries; q++) {
      const query = normalize(Array.from({ length: dim }, () => rng() * 2 - 1));
      const brute = vectors
        .map(v => ({ id: v.id, score: dotProduct(query, v.vector) }))
        .sort((a, b) => b.score - a.score)
        .slice(0, topK);
      const approx = await graph.search(query, topK, 64);

      expect(approx.length).toBe(topK);
      for (let i = 1; i < approx.length; i++) {
        expect(approx[i - 1].score).toBeGreaterThanOrEqual(approx[i].score);
      }

      const bruteSet = new Set(brute.map(r => r.id));
      const hits = approx.filter(r => bruteSet.has(r.id)).length;
      totalRecall += hits / topK;
    }

    const avgRecall = totalRecall / numQueries;
    expect(avgRecall).toBeGreaterThanOrEqual(0.8);
  });
});
