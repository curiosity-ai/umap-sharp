using System;
using System.Collections.Generic;
using System.Linq;

namespace UMAP
{
    /// <summary>
    /// HDBSCAN over points in a low-dimensional space: the clusterer to pair with a UMAP projection.
    /// </summary>
    /// <remarks>
    /// UMAP keeps local density, so the topics of an embedding come out as dense blobs of every shape and size with sparse
    /// points between them. HDBSCAN finds exactly that - clusters of varying density, noise left unlabelled - and needs no
    /// cluster count. The steps are Campello, Moulavi and Sander's:
    /// <list type="number">
    /// <item>the core distance of a point is the distance to its <see cref="HdbscanOptions.MinSamples"/>-th neighbour (a kd-tree finds them);</item>
    /// <item>the mutual reachability distance of two points is the largest of their two core distances and their distance;</item>
    /// <item>a minimum spanning tree over mutual reachability, taken from the k-nearest-neighbour graph (exact in practice in
    /// two or three dimensions with k of 15 or more; components it leaves apart are joined at infinite distance);</item>
    /// <item>the single-linkage hierarchy of that tree, condensed with <see cref="HdbscanOptions.MinClusterSize"/>;</item>
    /// <item>clusters chosen by excess of mass: a cluster is kept unless its children are, together, more stable.</item>
    /// </list>
    /// Runs in O(n·k·log n), so it suits the output of <see cref="Umap.GetEmbedding"/> rather than the original vectors:
    /// a kd-tree stops pruning in high dimensions.
    /// </remarks>
    public static class Hdbscan
    {
        /// <summary>Clusters <paramref name="points"/>, each an array of the same (small) number of coordinates.</summary>
        public static HdbscanResult Cluster(float[][] points, HdbscanOptions options = null)
        {
            if (points is null) throw new ArgumentNullException(nameof(points));

            var n = points.Length;
            if (n == 0) return HdbscanResult.Empty(0);

            var dims = points[0].Length;
            var flat = new float[n * dims];

            for (var i = 0; i < n; i++)
            {
                if (points[i].Length != dims) throw new ArgumentException("Every point must have the same number of coordinates.", nameof(points));
                Array.Copy(points[i], 0, flat, i * dims, dims);
            }

            return Cluster(flat, dims, options);
        }

        /// <summary>Clusters points given as one flat array, <paramref name="dims"/> coordinates per point.</summary>
        public static HdbscanResult Cluster(float[] points, int dims, HdbscanOptions options = null)
        {
            if (points is null) throw new ArgumentNullException(nameof(points));
            if (dims <= 0) throw new ArgumentOutOfRangeException(nameof(dims));

            options = options ?? new HdbscanOptions();

            var n              = points.Length / dims;
            var minClusterSize = Math.Max(2, options.MinClusterSize);
            var minSamples     = Math.Max(1, options.MinSamples ?? minClusterSize);
            var k              = Math.Min(Math.Max(n - 1, 1), Math.Max(minSamples, options.Neighbors));

            if (n < minClusterSize || n < 2) return HdbscanResult.Empty(n);

            // 1. Neighbours and core distances.
            var tree   = new KdTree(points, dims);
            var nbr    = new int[n * k];
            var nd     = new double[n * k];
            var counts = new int[n];
            var core   = new double[n];
            var ti     = new int[k];
            var td     = new double[k];

            for (var i = 0; i < n; i++)
            {
                var c = tree.Nearest(i, k, ti, td);
                counts[i] = c;

                for (var j = 0; j < c; j++)
                {
                    nbr[i * k + j] = ti[j];
                    nd[i * k + j]  = td[j];
                }

                core[i] = c == 0 ? double.PositiveInfinity : td[Math.Min(minSamples, c) - 1];
            }

            // 2-3. Mutual reachability edges of the kNN graph, then Kruskal.
            var m = 0;
            for (var i = 0; i < n; i++) m += counts[i];

            var ea = new int[m];
            var eb = new int[m];
            var ew = new double[m];
            var e  = 0;

            for (var i = 0; i < n; i++)
            {
                for (var j = 0; j < counts[i]; j++)
                {
                    var b = nbr[i * k + j];
                    ea[e] = i;
                    eb[e] = b;
                    ew[e] = Math.Max(Math.Max(core[i], core[b]), nd[i * k + j]);
                    e++;
                }
            }

            var order = new int[m];
            for (var i = 0; i < m; i++) order[i] = i;
            Array.Sort((double[])ew.Clone(), order);

            var nodes  = 2 * n - 1;
            var uf     = new int[nodes];
            var size   = new int[nodes];
            var left   = new int[nodes];
            var right  = new int[nodes];
            var height = new double[nodes];

            for (var i = 0; i < nodes; i++)
            {
                uf[i]   = i;
                size[i] = i < n ? 1 : 0;
            }

            int Find(int x)
            {
                while (uf[x] != x)
                {
                    uf[x] = uf[uf[x]];
                    x     = uf[x];
                }
                return x;
            }

            var next = n;

            void Merge(int a, int b, double h)
            {
                left[next]   = a;
                right[next]  = b;
                height[next] = h;
                size[next]   = size[a] + size[b];
                uf[a]        = next;
                uf[b]        = next;
                next++;
            }

            for (var o = 0; o < m && next < nodes; o++)
            {
                var ed = order[o];
                var a  = Find(ea[ed]);
                var b  = Find(eb[ed]);
                if (a != b) Merge(a, b, ew[ed]);
            }

            // Components the kNN graph never joined meet at infinite distance (lambda 0).
            if (next < nodes)
            {
                var roots = new List<int>();
                for (var i = 0; i < next; i++) if (uf[i] == i) roots.Add(i);

                var acc = roots[0];
                for (var r = 1; r < roots.Count; r++)
                {
                    var at = next;
                    Merge(acc, roots[r], double.PositiveInfinity);
                    acc = at;
                }
            }

            var root = nodes - 1;

            // 4. The condensed tree: rows of (parent cluster, child, lambda, child size); a child >= n is a cluster.
            var cParent = new List<int>();
            var cChild  = new List<int>();
            var cLambda = new List<double>();
            var cSize   = new List<int>();
            var leaves  = new Stack<int>();

            void FallOut(int node, int label, double lam)
            {
                leaves.Clear();
                leaves.Push(node);

                while (leaves.Count > 0)
                {
                    var x = leaves.Pop();

                    if (x < n)
                    {
                        cParent.Add(label);
                        cChild.Add(x);
                        cLambda.Add(lam);
                        cSize.Add(1);
                    }
                    else
                    {
                        leaves.Push(left[x]);
                        leaves.Push(right[x]);
                    }
                }
            }

            void Row(int parent, int child, double lam, int count)
            {
                cParent.Add(parent);
                cChild.Add(child);
                cLambda.Add(lam);
                cSize.Add(count);
            }

            var nextLabel = n + 1;
            var work      = new Stack<KeyValuePair<int, int>>();
            work.Push(new KeyValuePair<int, int>(root, n));

            while (work.Count > 0)
            {
                var item  = work.Pop();
                var node  = item.Key;
                var label = item.Value;

                if (node < n)
                {
                    Row(label, node, double.PositiveInfinity, 1);
                    continue;
                }

                var lam = height[node] > 0 ? 1 / height[node] : double.PositiveInfinity;
                var l   = left[node];
                var r   = right[node];
                var ls  = size[l];
                var rs  = size[r];

                if (ls >= minClusterSize && rs >= minClusterSize)
                {
                    var ll = nextLabel++;
                    var rl = nextLabel++;
                    Row(label, ll, lam, ls);
                    Row(label, rl, lam, rs);
                    work.Push(new KeyValuePair<int, int>(r, rl));
                    work.Push(new KeyValuePair<int, int>(l, ll));
                }
                else if (ls < minClusterSize && rs < minClusterSize)
                {
                    FallOut(node, label, lam);
                }
                else if (ls < minClusterSize)
                {
                    FallOut(l, label, lam);
                    work.Push(new KeyValuePair<int, int>(r, label));
                }
                else
                {
                    FallOut(r, label, lam);
                    work.Push(new KeyValuePair<int, int>(l, label));
                }
            }

            // Infinite lambdas (duplicate points) count as the largest finite one.
            var maxFinite = 0.0;
            foreach (var v in cLambda) if (!double.IsInfinity(v) && v > maxFinite) maxFinite = v;

            var cap = maxFinite > 0 ? maxFinite : 1;
            for (var i = 0; i < cLambda.Count; i++) if (double.IsInfinity(cLambda[i])) cLambda[i] = cap;

            // 5. Stability, then excess-of-mass selection.
            var clusters = nextLabel - n;
            var birth    = new double[clusters];
            var parentOf = new int[clusters];
            for (var c = 0; c < clusters; c++) parentOf[c] = -1;

            for (var i = 0; i < cChild.Count; i++)
            {
                if (cChild[i] < n) continue;
                birth[cChild[i] - n]    = cLambda[i];
                parentOf[cChild[i] - n] = cParent[i] - n;
            }

            var stability = new double[clusters];
            for (var i = 0; i < cChild.Count; i++)
            {
                var c = cParent[i] - n;
                stability[c] += (cLambda[i] - birth[c]) * cSize[i];
            }

            var children = new List<int>[clusters];
            for (var c = 0; c < clusters; c++) children[c] = new List<int>();
            for (var c = 1; c < clusters; c++) children[parentOf[c]].Add(c);

            var selected = new bool[clusters];
            var subtree  = (double[])stability.Clone();

            // Labels grow downwards, so walking them in reverse visits every child before its parent.
            for (var c = clusters - 1; c >= 0; c--)
            {
                var kids = children[c];

                if (kids.Count == 0)
                {
                    selected[c] = true;
                    continue;
                }

                var sum = 0.0;
                foreach (var x in kids) sum += subtree[x];

                if (c == 0 && !options.AllowSingleCluster)
                {
                    subtree[c] = sum;
                    continue;
                }

                if (sum > stability[c]) subtree[c] = sum;
                else selected[c] = true;
            }

            if (!options.AllowSingleCluster) selected[0] = false;

            // A selected cluster drops every selection below it.
            var final = new bool[clusters];
            var pick  = new Stack<int>();
            pick.Push(0);

            while (pick.Count > 0)
            {
                var c = pick.Pop();

                if (selected[c])
                {
                    final[c] = true;
                    continue;
                }

                foreach (var x in children[c]) pick.Push(x);
            }

            // A point belongs to the selected cluster above the cluster it fell out of.
            var owner = new int[clusters];
            for (var c = 0; c < clusters; c++)
            {
                var x = c;
                while (x >= 0 && !final[x]) x = parentOf[x];
                owner[c] = x;
            }

            var raw   = new int[n];
            var lamOf = new double[n];
            for (var i = 0; i < n; i++) raw[i] = -1;

            for (var i = 0; i < cChild.Count; i++)
            {
                if (cChild[i] >= n) continue;
                raw[cChild[i]]   = owner[cParent[i] - n];
                lamOf[cChild[i]] = cLambda[i];
            }

            // Clusters are numbered by size, largest first.
            var memberCount = new Dictionary<int, int>();
            for (var i = 0; i < n; i++)
            {
                if (raw[i] < 0) continue;
                memberCount.TryGetValue(raw[i], out var count);
                memberCount[raw[i]] = count + 1;
            }

            var ranked  = memberCount.OrderByDescending(kv => kv.Value).ThenBy(kv => kv.Key).Select(kv => kv.Key).ToArray();
            var relabel = new Dictionary<int, int>();
            for (var i = 0; i < ranked.Length; i++) relabel[ranked[i]] = i;

            var labels        = new int[n];
            var probabilities = new float[n];
            var maxLam        = new double[ranked.Length];

            for (var i = 0; i < n; i++)
            {
                labels[i] = -1;
                if (raw[i] < 0) continue;

                var l = relabel[raw[i]];
                labels[i] = l;
                if (lamOf[i] > maxLam[l]) maxLam[l] = lamOf[i];
            }

            for (var i = 0; i < n; i++)
            {
                if (labels[i] >= 0) probabilities[i] = maxLam[labels[i]] > 0 ? (float)Math.Min(1, lamOf[i] / maxLam[labels[i]]) : 1f;
            }

            var stab = new double[ranked.Length];
            for (var i = 0; i < ranked.Length; i++) stab[i] = stability[ranked[i]];

            return new HdbscanResult(labels, probabilities, ranked.Length, stab);
        }

        /// <summary><paramref name="count"/> members of a cluster picked evenly at random (seeded), e.g. to summarize what it is about.</summary>
        public static int[] SampleMembers(IReadOnlyList<int> members, int count, int seed = 1)
        {
            var a    = members.ToArray();
            var rnd  = new Random(seed);
            var take = Math.Min(count, a.Length);

            for (var i = 0; i < take; i++)
            {
                var j = i + rnd.Next(a.Length - i);
                var t = a[i];
                a[i] = a[j];
                a[j] = t;
            }

            Array.Resize(ref a, take);
            return a;
        }
    }

    /// <summary>The settings of <see cref="Hdbscan.Cluster(float[], int, HdbscanOptions)"/>.</summary>
    public sealed class HdbscanOptions
    {
        /// <summary>The smallest group of points that counts as a cluster.</summary>
        public int MinClusterSize { get; set; } = 15;

        /// <summary>How many neighbours make a point "core": larger is more conservative, with more noise. Defaults to <see cref="MinClusterSize"/>.</summary>
        public int? MinSamples { get; set; }

        /// <summary>Neighbours per point in the graph the spanning tree is taken from (at least <see cref="MinSamples"/>).</summary>
        public int Neighbors { get; set; } = 15;

        /// <summary>Whether the whole data set may be one cluster when nothing splits it.</summary>
        public bool AllowSingleCluster { get; set; }
    }

    /// <summary>What <see cref="Hdbscan"/> found.</summary>
    public sealed class HdbscanResult
    {
        public HdbscanResult(int[] labels, float[] probabilities, int clusterCount, double[] stability)
        {
            Labels        = labels;
            Probabilities = probabilities;
            ClusterCount  = clusterCount;
            Stability     = stability;
        }

        /// <summary>The cluster of each point, from 0; -1 for noise. Clusters are numbered by size, largest first.</summary>
        public int[] Labels { get; }

        /// <summary>How firmly each point belongs to its cluster, 0 to 1 (0 for noise).</summary>
        public float[] Probabilities { get; }

        /// <summary>How many clusters were found.</summary>
        public int ClusterCount { get; }

        /// <summary>The stability (excess of mass) of each cluster, by label.</summary>
        public double[] Stability { get; }

        /// <summary>The members of each cluster, by label.</summary>
        public int[][] Members()
        {
            var lists = new List<int>[ClusterCount];
            for (var c = 0; c < ClusterCount; c++) lists[c] = new List<int>();
            for (var i = 0; i < Labels.Length; i++) if (Labels[i] >= 0) lists[Labels[i]].Add(i);
            return lists.Select(l => l.ToArray()).ToArray();
        }

        internal static HdbscanResult Empty(int n)
        {
            var labels = new int[n];
            for (var i = 0; i < n; i++) labels[i] = -1;
            return new HdbscanResult(labels, new float[n], 0, new double[0]);
        }
    }

    /// <summary>A static kd-tree over points in a flat array: an index permutation, split in place at medians.</summary>
    internal sealed class KdTree
    {
        private const int LEAF = 12;

        private readonly float[]  _points;
        private readonly int      _dims;
        private readonly int[]    _index;
        private readonly int[]    _lo;
        private readonly int[]    _hi;
        private readonly int[]    _axis;
        private readonly double[] _split;
        private readonly int[]    _left;
        private readonly int[]    _right;
        private          int      _nodeCount;

        public KdTree(float[] points, int dims)
        {
            _points = points;
            _dims   = dims;

            var n = points.Length / dims;
            _index = new int[n];
            for (var i = 0; i < n; i++) _index[i] = i;

            // Leaves hold at least LEAF / 2 points, so there are at most 2n / LEAF of them and twice that many nodes.
            var cap = 4 * ((n + LEAF - 1) / LEAF) + 2;
            _lo    = new int[cap];
            _hi    = new int[cap];
            _axis  = new int[cap];
            _split = new double[cap];
            _left  = new int[cap];
            _right = new int[cap];

            for (var i = 0; i < cap; i++)
            {
                _left[i]  = -1;
                _right[i] = -1;
            }

            if (n > 0) Build(0, n);
        }

        private int Build(int lo, int hi)
        {
            var node = _nodeCount++;
            _lo[node] = lo;
            _hi[node] = hi;

            if (hi - lo <= LEAF) return node;

            // Split on the axis of widest spread.
            var best       = 0;
            var bestSpread = -1.0;

            for (var a = 0; a < _dims; a++)
            {
                var mn = double.PositiveInfinity;
                var mx = double.NegativeInfinity;

                for (var i = lo; i < hi; i++)
                {
                    var v = _points[_index[i] * _dims + a];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }

                if (mx - mn > bestSpread)
                {
                    bestSpread = mx - mn;
                    best       = a;
                }
            }

            var mid = (lo + hi) >> 1;
            Select(lo, hi - 1, mid, best);
            _axis[node]  = best;
            _split[node] = _points[_index[mid] * _dims + best];
            _left[node]  = Build(lo, mid);
            _right[node] = Build(mid, hi);
            return node;
        }

        /// <summary>Quickselect: puts the k-th smallest (on axis <paramref name="a"/>) at k, smaller before, larger after.</summary>
        private void Select(int lo, int hi, int k, int a)
        {
            while (hi > lo)
            {
                var pivot = _points[_index[(lo + hi) >> 1] * _dims + a];
                var i     = lo;
                var j     = hi;

                while (i <= j)
                {
                    while (_points[_index[i] * _dims + a] < pivot) i++;
                    while (_points[_index[j] * _dims + a] > pivot) j--;

                    if (i <= j)
                    {
                        var t = _index[i];
                        _index[i] = _index[j];
                        _index[j] = t;
                        i++;
                        j--;
                    }
                }

                if (k <= j) hi = j;
                else if (k >= i) lo = i;
                else return;
            }
        }

        /// <summary>
        /// The <paramref name="k"/> nearest neighbours of point <paramref name="q"/> (itself excluded), nearest first, written
        /// to <paramref name="outIdx"/> and <paramref name="outDist"/> (Euclidean distances). Returns how many were found.
        /// </summary>
        public int Nearest(int q, int k, int[] outIdx, double[] outDist)
        {
            var count = 0;
            if (_nodeCount > 0) Visit(0, q, k, outIdx, outDist, ref count);
            for (var i = 0; i < count; i++) outDist[i] = Math.Sqrt(outDist[i]);
            return count;
        }

        private void Visit(int node, int q, int k, int[] outIdx, double[] outDist, ref int count)
        {
            var qo = q * _dims;

            if (_left[node] < 0)
            {
                for (var i = _lo[node]; i < _hi[node]; i++)
                {
                    var j = _index[i];
                    if (j == q) continue;

                    var s = 0.0;
                    for (var a = 0; a < _dims; a++)
                    {
                        var t = (double)_points[j * _dims + a] - _points[qo + a];
                        s += t * t;
                    }

                    Consider(j, s, k, outIdx, outDist, ref count);
                }
                return;
            }

            var diff = _points[qo + _axis[node]] - _split[node];
            var near = diff < 0 ? _left[node] : _right[node];
            var far  = diff < 0 ? _right[node] : _left[node];

            Visit(near, q, k, outIdx, outDist, ref count);
            if (count < k || diff * diff < outDist[k - 1]) Visit(far, q, k, outIdx, outDist, ref count);
        }

        // A sorted insertion list: k is small.
        private static void Consider(int j, double dist2, int k, int[] outIdx, double[] outDist, ref int count)
        {
            int pos;

            if (count < k) pos = count++;
            else if (dist2 < outDist[k - 1]) pos = k - 1;
            else return;

            while (pos > 0 && outDist[pos - 1] > dist2)
            {
                outDist[pos] = outDist[pos - 1];
                outIdx[pos]  = outIdx[pos - 1];
                pos--;
            }

            outDist[pos] = dist2;
            outIdx[pos]  = j;
        }
    }
}
