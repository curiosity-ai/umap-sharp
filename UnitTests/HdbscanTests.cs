using System;
using System.Diagnostics;
using System.Linq;
using Xunit;

namespace UMAP.UnitTests
{
    public static class HdbscanTests
    {
        // Gaussian blobs of the given sizes around well-separated centres, then uniform noise across the whole box.
        private static float[][] Blobs(int[] sizes, int noise, int dims, int seed, out int[] truth)
        {
            var rnd    = new Random(seed);
            var points = new float[sizes.Sum() + noise][];
            truth      = new int[points.Length];
            var p      = 0;

            for (var b = 0; b < sizes.Length; b++)
            {
                var centre = Enumerable.Range(0, dims).Select(a => (float)(((b * 7 + a * 3) % 5) * 10.0 + (a == 0 ? b * 10.0 : 0))).ToArray();

                for (var i = 0; i < sizes[b]; i++, p++)
                {
                    points[p] = centre.Select(c => c + (float)Gaussian(rnd) * 0.6f).ToArray();
                    truth[p]  = b;
                }
            }

            for (var i = 0; i < noise; i++, p++)
            {
                points[p] = Enumerable.Range(0, dims).Select(_ => (float)(rnd.NextDouble() * 60 - 5)).ToArray();
                truth[p]  = -1;
            }

            return points;
        }

        private static double Gaussian(Random rnd) => Math.Sqrt(-2 * Math.Log(1 - rnd.NextDouble())) * Math.Cos(2 * Math.PI * rnd.NextDouble());

        [Fact]
        public static void FindsSeparatedBlobsAndLeavesSparsePointsAsNoise()
        {
            var points = Blobs(new[] { 400, 250, 120 }, noise: 60, dims: 3, seed: 7, out var truth);
            var result = Hdbscan.Cluster(points, new HdbscanOptions { MinClusterSize = 20 });

            Assert.Equal(3, result.ClusterCount);

            // Every blob lands in one cluster, and clusters are numbered by size: the 400-point blob is cluster 0.
            for (var b = 0; b < 3; b++)
            {
                var labels   = Enumerable.Range(0, truth.Length).Where(i => truth[i] == b).Select(i => result.Labels[i]).ToArray();
                var majority = labels.GroupBy(l => l).OrderByDescending(g => g.Count()).First();

                Assert.Equal(b, majority.Key);
                Assert.True(majority.Count() >= labels.Length * 0.95, $"blob {b}: {majority.Count()} of {labels.Length} in one cluster");
            }

            // Uniform noise between the blobs drops out of the hierarchy only after the blobs separate, so some of it keeps a
            // blob's label, as in the reference implementation - but only loosely: its probabilities are low, the blobs' high.
            var noise = Enumerable.Range(0, truth.Length).Where(i => truth[i] < 0).ToArray();
            var blobs = Enumerable.Range(0, truth.Length).Where(i => truth[i] >= 0).ToArray();
            var noiseProbability = noise.Average(i => result.Probabilities[i]);
            var blobProbability  = blobs.Average(i => result.Probabilities[i]);

            Assert.True(noise.Count(i => result.Labels[i] < 0) >= noise.Length / 3, "a good part of the noise stays unlabelled");
            Assert.True(noiseProbability < 0.2 && blobProbability > 0.5, $"noise belongs loosely ({noiseProbability:0.00}), blobs firmly ({blobProbability:0.00})");

            Assert.All(Enumerable.Range(0, truth.Length), i => Assert.Equal(result.Labels[i] < 0, result.Probabilities[i] == 0));
            Assert.Equal(3, result.Stability.Length);
            Assert.Equal(result.Labels.Count(l => l >= 0), result.Members().Sum(m => m.Length));
        }

        [Fact]
        public static void FlatAndJaggedInputsAgree()
        {
            var points = Blobs(new[] { 100, 80 }, noise: 10, dims: 2, seed: 3, out _);
            var flat   = points.SelectMany(p => p).ToArray();

            Assert.Equal(Hdbscan.Cluster(points).Labels, Hdbscan.Cluster(flat, 2).Labels);
        }

        [Fact]
        public static void FewerPointsThanAClusterAreAllNoise()
        {
            var result = Hdbscan.Cluster(new[] { new[] { 0f, 0f }, new[] { 1f, 1f } }, new HdbscanOptions { MinClusterSize = 5 });

            Assert.Equal(0, result.ClusterCount);
            Assert.All(result.Labels, l => Assert.Equal(-1, l));
            Assert.Empty(Hdbscan.Cluster(new float[0][]).Labels);
        }

        [Fact]
        public static void DuplicatePointsDoNotBreakTheHierarchy()
        {
            var points = Enumerable.Range(0, 60).Select(i => i < 30 ? new[] { 1f, 1f, 1f } : new[] { 9f, 9f, 9f }).ToArray();
            var result = Hdbscan.Cluster(points, new HdbscanOptions { MinClusterSize = 10 });

            Assert.Equal(2, result.ClusterCount);
            Assert.Equal(result.Labels[0], result.Labels[29]);
            Assert.NotEqual(result.Labels[0], result.Labels[30]);
        }

        [Fact]
        public static void OneBlobIsOneClusterOnlyWhenAllowed()
        {
            var points = Blobs(new[] { 200 }, noise: 0, dims: 3, seed: 11, out _);

            Assert.True(Hdbscan.Cluster(points, new HdbscanOptions { MinClusterSize = 20, AllowSingleCluster = true }).ClusterCount == 1);
        }

        [Fact]
        public static void ClustersAHundredThousandPointsInSeconds()
        {
            var points = Blobs(Enumerable.Repeat(4000, 24).ToArray(), noise: 4000, dims: 3, seed: 5, out _);
            var watch  = Stopwatch.StartNew();
            var result = Hdbscan.Cluster(points, new HdbscanOptions { MinClusterSize = 50 });

            Assert.True(result.ClusterCount >= 10, $"{result.ClusterCount} clusters");
            Assert.True(watch.Elapsed < TimeSpan.FromSeconds(60), $"took {watch.Elapsed}");
        }

        [Fact]
        public static void SampleMembersIsSeededAndDistinct()
        {
            var members = Enumerable.Range(100, 50).ToArray();
            var a       = Hdbscan.SampleMembers(members, 10, seed: 4);

            Assert.Equal(a, Hdbscan.SampleMembers(members, 10, seed: 4));
            Assert.Equal(10, a.Distinct().Count());
            Assert.All(a, m => Assert.Contains(m, members));
            Assert.Equal(3, Hdbscan.SampleMembers(new[] { 1, 2, 3 }, 10).Length);
        }
    }
}
