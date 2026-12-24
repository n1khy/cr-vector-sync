import { dotProduct } from './math.js';
import { PriorityQueue } from './priority_queue.js';

export interface HNSWNode {
  id: string;
  vector: Float32Array;
  level: number;
  neighbors: Map<number, Set<string>>;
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

  constructor(m: number = 16, efConstruction: number = 64) {
    this.M = Math.max(2, m);
    this.efConstruction = Math.max(1, efConstruction);
  }

  private randomLevel(): number {
    const mL = 1 / Math.log(this.M);
    return Math.floor(-Math.log(Math.max(Math.random(), 1e-12)) * mL);
  }

  private distance(a: Float32Array, b: Float32Array): number {
    return -dotProduct(a, b);
  }

  private searchLayer(query: Float32Array, entryId: string, ef: number, level: number): Candidate[] {
    const entryNode = this.nodes.get(entryId);
    if (!entryNode) return [];

    const entryDist = this.distance(query, entryNode.vector);
    const visited = new Set<string>([entryId]);
    const candidates = new PriorityQueue<Candidate>(false); // min-heap by dist
    const results = new PriorityQueue<Candidate>(true); // max-heap by dist (worst on top)

    candidates.push({ id: entryId, dist: entryDist }, entryDist);
    results.push({ id: entryId, dist: entryDist }, entryDist);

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
        if (!currentWorst || dist < currentWorst.priority || results.size() < ef) {
          candidates.push({ id: neighborId, dist }, dist);
          results.push({ id: neighborId, dist }, dist);
          if (results.size() > ef) {
            results.pop();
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

  async insert(id: string, vectorArray: number[]) {
    const vector = new Float32Array(vectorArray);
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
    const candidates = this.searchLayer(query, currObj, ef, 0);

    return candidates.slice(0, topK).map(c => ({
      id: c.id,
      score: -c.dist
    }));
  }
}
