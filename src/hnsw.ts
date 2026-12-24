import { cosineDistance, dotProduct, euclideanDistance } from './math.js';
import { PriorityQueue } from './priority_queue.js';
import { VectorDistanceMetric } from './types.js';

export interface HNSWNode {
  id: string;
  vector: Float32Array;
  level: number;
  neighbors: Map<number, Set<string>>;
  deleted?: boolean;
}

interface Candidate {
  id: string;
  dist: number;
}

export class HNSWGraph {
  nodes: Map<string, HNSWNode> = new Map();
  entryPointId: string | null = null;
  maxLevel: number = 0;
  M: number = 16;
  efConstruction: number = 64;
  metric: VectorDistanceMetric = 'dot_product';

  constructor(m: number = 16, efConstruction: number = 64, metric: VectorDistanceMetric = 'dot_product') {
    this.M = Math.max(2, m);
    this.efConstruction = Math.max(1, efConstruction);
    this.metric = metric;
  }

  private randomLevel(): number {
    const mL = 1 / Math.log(this.M);
    return Math.floor(-Math.log(Math.max(Math.random(), 1e-12)) * mL);
  }

  private distance(a: Float32Array, b: Float32Array): number {
    switch (this.metric) {
      case 'cosine':
        return cosineDistance(a, b);
      case 'euclidean':
        return euclideanDistance(a, b);
      case 'dot_product':
      default:
        return -dotProduct(a, b);
    }
  }

  private scoreFromDistance(dist: number): number {
    switch (this.metric) {
      case 'cosine':
        return 1 - dist;
      case 'euclidean':
        return -dist;
      case 'dot_product':
      default:
        return -dist;
    }
  }

  private searchLayer(
    query: Float32Array,
    entryId: string,
    ef: number,
    level: number,
    excludeDeleted: boolean = false
  ): Candidate[] {
    const entryNode = this.nodes.get(entryId);
    if (!entryNode) return [];

    const entryDist = this.distance(query, entryNode.vector);
    const visited = new Set<string>([entryId]);
    const candidates = new PriorityQueue<Candidate>(false); // min-heap by dist
    const results = new PriorityQueue<Candidate>(true); // max-heap by dist (worst on top)

    candidates.push({ id: entryId, dist: entryDist }, entryDist);
    if (!excludeDeleted || !entryNode.deleted) {
      results.push({ id: entryId, dist: entryDist }, entryDist);
    }

    while (candidates.size() > 0) {
      const current = candidates.pop()!;
      const worst = results.peek();
      if (worst && current.dist > worst.priority && results.size() >= ef) {
        break;
      }

      const currentNode = this.nodes.get(current.id);
      const layerNeighbors = currentNode?.neighbors.get(level);
      if (!layerNeighbors) continue;

      for (const neighborId of layerNeighbors) {
        if (visited.has(neighborId)) continue;
        visited.add(neighborId);

        const neighborNode = this.nodes.get(neighborId);
        if (!neighborNode) continue;

        const dist = this.distance(query, neighborNode.vector);
        const currentWorst = results.peek();
        const isLive = !excludeDeleted || !neighborNode.deleted;

        if (!currentWorst || dist < currentWorst.priority || results.size() < ef) {
          candidates.push({ id: neighborId, dist }, dist);
          if (isLive) {
            results.push({ id: neighborId, dist }, dist);
            if (results.size() > ef) {
              results.pop();
            }
          }
        }
      }
    }

    return results.values().sort((a, b) => a.dist - b.dist);
  }

  private pruneNeighbors(node: HNSWNode, level: number, maxConn: number) {
    const neighborSet = node.neighbors.get(level);
    if (!neighborSet || neighborSet.size <= maxConn) return;

    const scored: Candidate[] = [];
    for (const neighborId of neighborSet) {
      const neighborNode = this.nodes.get(neighborId);
      if (!neighborNode) continue;
      scored.push({
        id: neighborId,
        dist: this.distance(node.vector, neighborNode.vector)
      });
    }
    scored.sort((a, b) => a.dist - b.dist);

    const keep = new Set(scored.slice(0, maxConn).map(c => c.id));
    node.neighbors.set(level, keep);
  }

  private removeLinks(node: HNSWNode) {
    const orphanedAtLevel0: HNSWNode[] = [];

    for (const [level, neighborIds] of node.neighbors) {
      const peers = Array.from(neighborIds).filter(pid => pid !== node.id && this.nodes.has(pid));
      for (const neighborId of peers) {
        const neighborNode = this.nodes.get(neighborId);
        const set = neighborNode?.neighbors.get(level);
        if (set) {
          set.delete(node.id);
          if (level === 0 && set.size === 0 && neighborNode) {
            orphanedAtLevel0.push(neighborNode);
          }
        }
      }
      neighborIds.clear();

      // Repair level-0 connectivity among former neighbors so overwriting a
      // bridge node cannot strand its neighbors in disconnected components.
      if (level === 0 && peers.length > 1) {
        const maxConn = this.M * 2;
        for (let i = 0; i < peers.length - 1; i++) {
          const a = this.nodes.get(peers[i]);
          const b = this.nodes.get(peers[i + 1]);
          if (!a || !b) continue;
          let aSet = a.neighbors.get(0);
          if (!aSet) {
            aSet = new Set();
            a.neighbors.set(0, aSet);
          }
          let bSet = b.neighbors.get(0);
          if (!bSet) {
            bSet = new Set();
            b.neighbors.set(0, bSet);
          }
          aSet.add(b.id);
          bSet.add(a.id);
          if (aSet.size > maxConn) this.pruneNeighbors(a, 0, maxConn);
          if (bSet.size > maxConn) this.pruneNeighbors(b, 0, maxConn);
        }
      }
    }

    // Reattach any level-0 neighbor left with zero edges to its closest remaining node.
    for (const orphan of orphanedAtLevel0) {
      const orphanSet = orphan.neighbors.get(0);
      if (orphanSet && orphanSet.size > 0) continue;

      let best: HNSWNode | null = null;
      let bestDist = Infinity;
      for (const candidate of this.nodes.values()) {
        if (candidate.id === node.id || candidate.id === orphan.id) continue;
        const candSet = candidate.neighbors.get(0);
        if (!candSet || candSet.size === 0) continue;
        const d = this.distance(orphan.vector, candidate.vector);
        if (d < bestDist) {
          bestDist = d;
          best = candidate;
        }
      }

      if (best) {
        const maxConn = this.M * 2;
        let oSet = orphan.neighbors.get(0);
        if (!oSet) {
          oSet = new Set();
          orphan.neighbors.set(0, oSet);
        }
        const bSet = best.neighbors.get(0)!;
        oSet.add(best.id);
        bSet.add(orphan.id);
        if (bSet.size > maxConn) this.pruneNeighbors(best, 0, maxConn);
      }
    }
  }

  delete(id: string): boolean {
    const node = this.nodes.get(id);
    if (!node || node.deleted) return false;
    node.deleted = true;
    return true;
  }

  has(id: string): boolean {
    const node = this.nodes.get(id);
    return Boolean(node && !node.deleted);
  }

  async insert(id: string, vectorArray: number[]) {
    const vector = new Float32Array(vectorArray);

    const existing = this.nodes.get(id);
    if (existing) {
      this.removeLinks(existing);
      existing.deleted = false;
      this.nodes.delete(id);
      if (this.entryPointId === id) {
        let nextEntry: HNSWNode | null = null;
        for (const n of this.nodes.values()) {
          if (!nextEntry || n.level > nextEntry.level) {
            nextEntry = n;
          }
        }
        this.entryPointId = nextEntry ? nextEntry.id : null;
        this.maxLevel = nextEntry ? nextEntry.level : 0;
      }
    }

    const level = this.randomLevel();
    const node: HNSWNode = {
      id,
      vector,
      level,
      neighbors: new Map()
    };

    for (let l = 0; l <= level; l++) {
      node.neighbors.set(l, new Set());
    }

    if (!this.entryPointId) {
      this.entryPointId = id;
      this.maxLevel = level;
      this.nodes.set(id, node);
      return;
    }

    this.nodes.set(id, node);

    let currObj = this.entryPointId;
    for (let lc = this.maxLevel; lc > level; lc--) {
      const closest = this.searchLayer(vector, currObj, 1, lc);
      if (closest.length > 0) {
        currObj = closest[0].id;
      }
    }

    const startLevel = Math.min(level, this.maxLevel);
    for (let lc = startLevel; lc >= 0; lc--) {
      const maxConn = lc === 0 ? this.M * 2 : this.M;
      const candidates = this.searchLayer(vector, currObj, this.efConstruction, lc);
      const selected = candidates.filter(c => c.id !== id).slice(0, maxConn);

      const nodeNeighbors = node.neighbors.get(lc)!;
      for (const candidate of selected) {
        nodeNeighbors.add(candidate.id);
        const neighborNode = this.nodes.get(candidate.id);
        if (!neighborNode) continue;
        let neighborSet = neighborNode.neighbors.get(lc);
        if (!neighborSet) {
          neighborSet = new Set();
          neighborNode.neighbors.set(lc, neighborSet);
        }
        neighborSet.add(id);
        if (neighborSet.size > maxConn) {
          this.pruneNeighbors(neighborNode, lc, maxConn);
        }
      }

      if (candidates.length > 0) {
        currObj = candidates[0].id;
      }
    }

    if (level > this.maxLevel) {
      this.maxLevel = level;
      this.entryPointId = id;
    }
  }

  async search(queryArray: number[], topK: number = 5, efSearch?: number): Promise<{ id: string; score: number }[]> {
    if (!this.entryPointId || topK <= 0) {
      return [];
    }

    const query = new Float32Array(queryArray);
    let currObj = this.entryPointId;

    for (let lc = this.maxLevel; lc >= 1; lc--) {
      const closest = this.searchLayer(query, currObj, 1, lc);
      if (closest.length > 0) {
        currObj = closest[0].id;
      }
    }

    const ef = Math.max(topK, efSearch ?? this.efConstruction);
    let candidates = this.searchLayer(query, currObj, ef, 0, true);

    if (candidates.length < topK && currObj !== this.entryPointId) {
      const fallback = this.searchLayer(query, this.entryPointId, ef, 0, true);
      const merged = new Map<string, Candidate>();
      for (const c of candidates) merged.set(c.id, c);
      for (const c of fallback) {
        if (!merged.has(c.id)) merged.set(c.id, c);
      }
      candidates = Array.from(merged.values()).sort((a, b) => a.dist - b.dist);
    }

    return candidates.slice(0, topK).map(c => ({
      id: c.id,
      score: this.scoreFromDistance(c.dist)
    }));
  }
}
