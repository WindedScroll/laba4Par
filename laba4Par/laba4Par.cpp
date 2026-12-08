#include <iostream>
#include <vector>
#include <mpi.h>
#include <iomanip>
#include <limits>
#include <random>
#include <Windows.h>

using namespace std;

int getValidInput(int min_val, int max_val)
{
    int choice;
    while (true)
    {
        cin >> choice;
        if ( choice < min_val || choice > max_val)
        {
            cout << "Некоректний ввід. Будь ласка, введіть число від " << min_val << " до " << max_val << ": ";
        }
        else
        {
            cin.ignore((numeric_limits<streamsize>::max)(), '\n');
            return choice;
        }
    }
}

inline double countPolynom(double a, double b)
{
    return 1.25 * a * a - 0.55 * a * b + 0.95 * b * b + 0.4 * a - 1.5 * b + 2.5;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank == 0)
    {
        SetConsoleCP(65001);
        SetConsoleOutputCP(65001);
    }

    int N = 0;
    vector<double> A, B, C_seq, C_par;
    double start_seq = 0.0, end_seq = 0.0;

    if (rank == 0)
    {
        cout << "=== Лабораторна робота №4: Обчислення поліному з MPI (Варіант 4) ===\n";
        cout << "Кількість активних MPI-процесів: " << size << "\n";
        cout << "Введіть розмірність масивів A і B (від 10000 до 1000000): ";
        N = getValidInput(10000, 1000000);

        A.resize(N);
        B.resize(N);
        C_seq.resize(N);
        C_par.resize(N);

        random_device rd;
        mt19937 gen(rd());
        uniform_real_distribution<double> dis(1.0, 1000.0);
        for (int i = 0; i < N; ++i)
        {
            A[i] = dis(gen);
            B[i] = dis(gen);
        }

        start_seq = MPI_Wtime();
        for (int i = 0; i < N; ++i)
        {
            C_seq[i] = countPolynom(A[i], B[i]);
        }
        end_seq = MPI_Wtime();
    }

    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);

    vector<int> sendcounts(size);
    vector<int> displs(size);
    int base_chunk = N / size;
    int remainder = N % size;

    int offset = 0;
    for (int i = 0; i < size; ++i)
    {
        sendcounts[i] = base_chunk + (i < remainder ? 1 : 0);
        displs[i] = offset;
        offset += sendcounts[i];
    }

    int local_n = sendcounts[rank];
    vector<double> local_A(local_n);
    vector<double> local_B(local_n);
    vector<double> local_C(local_n);
    MPI_Barrier(MPI_COMM_WORLD);
    double start_par = MPI_Wtime();

    MPI_Scatterv(A.data(), sendcounts.data(), displs.data(), MPI_DOUBLE,
        local_A.data(), local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Scatterv(B.data(), sendcounts.data(), displs.data(), MPI_DOUBLE,
        local_B.data(), local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    for (int i = 0; i < local_n; ++i)
    {
        local_C[i] = countPolynom(local_A[i], local_B[i]);
    }

    MPI_Gatherv(local_C.data(), local_n, MPI_DOUBLE,
        C_par.data(), sendcounts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double end_par = MPI_Wtime();

    double local_elapsed = end_par - start_par;
    double max_par_time = 0.0;
    MPI_Reduce(&local_elapsed, &max_par_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        cout << fixed << setprecision(6);
        cout << "\n--- Результати замірів часу ---\n";
        cout << "Послідовний час (1 процес): " << (end_seq - start_seq) << " с\n";
        cout << "Паралельний час (" << size << " процесів, включно з пересилкою даних): " << max_par_time << " с\n";

        cout << fixed << setprecision(2);
        cout << "\nВхідні дані та результати обчислення поліному:\n";
        cout << "Перші 3 елементи:\n";
        for (int i = 0; i < 3; ++i)
        {
            cout << "i = " << i << ": A[" << i << "] = " << A[i]
                << ", B[" << i << "] = " << B[i]
                << " -> C_seq[" << i << "] = " << C_seq[i]
                << " | C_par[" << i << "] = " << C_par[i] << "\n";
        }
        cout << "...\nОстанні 3 елементи:\n";
        for (int i = N - 3; i < N; ++i)
        {
            cout << "i = " << i << ": A[" << i << "] = " << A[i]
                << ", B[" << i << "] = " << B[i]
                << " -> C_seq[" << i << "] = " << C_seq[i]
                << " | C_par[" << i << "] = " << C_par[i] << "\n";
        }
    }

    MPI_Finalize();
    return 0;
}