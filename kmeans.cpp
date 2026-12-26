// Implementation of the KMeans Algorithm
// reference: http://mnemstudio.org/clustering-k-means-example-1.htm

#include <iostream>
#include <vector>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include <algorithm>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

using namespace std;

static inline double squaredDistance(const double* a, const double* b, int n)
{
	int i = 0;

	if(n >= 16)
	{
#if defined(__AVX2__)
		__m256d acc0 = _mm256_setzero_pd();
		__m256d acc1 = _mm256_setzero_pd();
		for(; i + 8 <= n; i += 8)
		{
			__m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
			__m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4));
			acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(d0, d0));
			acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(d1, d1));
		}
		__m256d acc = _mm256_add_pd(acc0, acc1);
		__m128d lo = _mm256_castpd256_pd128(acc);
		__m128d hi = _mm256_extractf128_pd(acc, 1);
		__m128d s2 = _mm_add_pd(lo, hi);
		__m128d shuf = _mm_unpackhi_pd(s2, s2);
		double sum = _mm_cvtsd_f64(_mm_add_sd(s2, shuf));
		for(; i < n; i++)
		{
			double diff = a[i] - b[i];
			sum += diff * diff;
		}
		return sum;
#else
		double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
		for(; i + 4 <= n; i += 4)
		{
			double d0 = a[i] - b[i];
			double d1 = a[i + 1] - b[i + 1];
			double d2 = a[i + 2] - b[i + 2];
			double d3 = a[i + 3] - b[i + 3];
			sum0 += d0 * d0;
			sum1 += d1 * d1;
			sum2 += d2 * d2;
			sum3 += d3 * d3;
		}
		double sum = (sum0 + sum1) + (sum2 + sum3);
		for(; i < n; i++)
		{
			double diff = a[i] - b[i];
			sum += diff * diff;
		}
		return sum;
#endif
	}

	double sum = 0.0;
	for(; i < n; i++)
	{
		double diff = a[i] - b[i];
		sum += diff * diff;
	}
	return sum;
}

class Point
{
private:
	int id_point, id_cluster;
	vector<double> values;
	int total_values;
	string name;

public:
	Point(int id_point, const vector<double>& values, const string& name = "")
		: id_point(id_point), id_cluster(-1), values(values),
		  total_values(values.size()), name(name)
	{
	}

	int getID() const
	{
		return id_point;
	}

	void setCluster(int id_cluster)
	{
		this->id_cluster = id_cluster;
	}

	int getCluster() const
	{
		return id_cluster;
	}

	double getValue(int index) const
	{
		return values[index];
	}

	const double* getValuesData() const
	{
		return values.data();
	}

	int getTotalValues() const
	{
		return total_values;
	}

	void addValue(double value)
	{
		values.push_back(value);
		total_values = values.size();
	}

	const string& getName() const
	{
		return name;
	}
};

class Cluster
{
private:
	int id_cluster;
	vector<double> central_values;
	vector<Point> points;

public:
	Cluster(int id_cluster, const Point& point)
	{
		this->id_cluster = id_cluster;

		int total_values = point.getTotalValues();
		central_values.resize(total_values);

		const double* pvals = point.getValuesData();
		for(int i = 0; i < total_values; i++)
			central_values[i] = pvals[i];

		points.push_back(point);
	}

	void addPoint(const Point& point)
	{
		points.push_back(point);
	}

	bool removePoint(int id_point)
	{
		int total_points = points.size();

		for(int i = 0; i < total_points; i++)
		{
			if(points[i].getID() == id_point)
			{
				points.erase(points.begin() + i);
				return true;
			}
		}
		return false;
	}

	double getCentralValue(int index) const
	{
		return central_values[index];
	}

	const double* getCentralValuesData() const
	{
		return central_values.data();
	}

	double* getCentralValuesData()
	{
		return central_values.data();
	}

	void setCentralValue(int index, double value)
	{
		central_values[index] = value;
	}

	const Point& getPoint(int index) const
	{
		return points[index];
	}

	int getTotalPoints() const
	{
		return points.size();
	}

	int getID() const
	{
		return id_cluster;
	}
};

class KMeans
{
private:
	int K; // number of clusters
	int total_values, total_points, max_iterations;
	vector<Cluster> clusters;

	// return ID of nearest center (uses squared euclidean distance)
	int getIDNearestCenter(const Point& point) const
	{
		const double* pvals = point.getValuesData();
		double min_dist_sq = squaredDistance(clusters[0].getCentralValuesData(), pvals, total_values);
		int id_cluster_center = 0;

		for(int i = 1; i < K; i++)
		{
			double dist_sq = squaredDistance(clusters[i].getCentralValuesData(), pvals, total_values);

			if(dist_sq < min_dist_sq)
			{
				min_dist_sq = dist_sq;
				id_cluster_center = i;
			}
		}

		return id_cluster_center;
	}

public:
	KMeans(int K, int total_points, int total_values, int max_iterations)
	{
		this->K = K;
		this->total_points = total_points;
		this->total_values = total_values;
		this->max_iterations = max_iterations;
	}

	void run(vector<Point> & points)
	{
		if(K > total_points)
			return;

		vector<int> prohibited_indexes;

		// choose K distinct values for the centers of the clusters
		for(int i = 0; i < K; i++)
		{
			while(true)
			{
				int index_point = rand() % total_points;

				if(find(prohibited_indexes.begin(), prohibited_indexes.end(),
						index_point) == prohibited_indexes.end())
				{
					prohibited_indexes.push_back(index_point);
					points[index_point].setCluster(i);
					Cluster cluster(i, points[index_point]);
					clusters.push_back(cluster);
					break;
				}
			}
		}

		int iter = 1;

		while(true)
		{
			bool done = true;

			// associates each point to the nearest center
			for(int i = 0; i < total_points; i++)
			{
				int id_old_cluster = points[i].getCluster();
				int id_nearest_center = getIDNearestCenter(points[i]);

				if(id_old_cluster != id_nearest_center)
				{
					if(id_old_cluster != -1)
						clusters[id_old_cluster].removePoint(points[i].getID());

					points[i].setCluster(id_nearest_center);
					clusters[id_nearest_center].addPoint(points[i]);
					done = false;
				}
			}

			// recalculating the center of each cluster
			for(int i = 0; i < K; i++)
			{
				int total_points_cluster = clusters[i].getTotalPoints();
				if(total_points_cluster > 0)
				{
					double* center = clusters[i].getCentralValuesData();
					fill(center, center + total_values, 0.0);

					for(int p = 0; p < total_points_cluster; p++)
					{
						const double* pvals = clusters[i].getPoint(p).getValuesData();
						for(int j = 0; j < total_values; j++)
							center[j] += pvals[j];
					}

					for(int j = 0; j < total_values; j++)
						center[j] /= total_points_cluster;
				}
			}

			if(done == true || iter >= max_iterations)
			{
				cout << "Break in iteration " << iter << "\n\n";
				break;
			}

			iter++;
		}

		// shows elements of clusters
		for(int i = 0; i < K; i++)
		{
			int total_points_cluster =  clusters[i].getTotalPoints();

			cout << "Cluster " << clusters[i].getID() + 1 << endl;
			for(int j = 0; j < total_points_cluster; j++)
			{
				const Point& pt = clusters[i].getPoint(j);
				cout << "Point " << pt.getID() + 1 << ": ";
				for(int p = 0; p < total_values; p++)
					cout << pt.getValue(p) << " ";

				const string& point_name = pt.getName();

				if(point_name != "")
					cout << "- " << point_name;

				cout << endl;
			}

			cout << "Cluster values: ";

			for(int j = 0; j < total_values; j++)
				cout << clusters[i].getCentralValue(j) << " ";

			cout << "\n\n";
		}
	}
};

int main(int argc, char *argv[])
{
	srand (time(NULL));

	int total_points, total_values, K, max_iterations, has_name;

	cin >> total_points >> total_values >> K >> max_iterations >> has_name;

	vector<Point> points;
	string point_name;

	for(int i = 0; i < total_points; i++)
	{
		vector<double> values;

		for(int j = 0; j < total_values; j++)
		{
			double value;
			cin >> value;
			values.push_back(value);
		}

		if(has_name)
		{
			cin >> point_name;
			Point p(i, values, point_name);
			points.push_back(p);
		}
		else
		{
			Point p(i, values);
			points.push_back(p);
		}
	}

	KMeans kmeans(K, total_points, total_values, max_iterations);
	kmeans.run(points);

	return 0;
}
