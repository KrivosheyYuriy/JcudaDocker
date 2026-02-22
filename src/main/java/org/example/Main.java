package org.example;

import jcuda.Pointer;
import jcuda.Sizeof;
import jcuda.jcublas.JCublas;
import jcuda.runtime.JCuda;
import jcuda.runtime.cudaEvent_t;

import static jcuda.runtime.JCuda.*;

public class Main {
    public static void main(String[] args) {
        int N = 2000;
        int size = N * N;

        float[] h_A = new float[size];
        float[] h_B = new float[size];
        float[] h_C = new float[size];

        for (int i = 0; i < size; i++) {
            h_A[i] = (float) Math.random();
            h_B[i] = (float) Math.random();
        }

        // Инициализация
        JCublas.cublasInit();
        Pointer d_A = new Pointer();
        Pointer d_B = new Pointer();
        Pointer d_C = new Pointer();

        JCublas.cublasAlloc(size, Sizeof.FLOAT, d_A);
        JCublas.cublasAlloc(size, Sizeof.FLOAT, d_B);
        JCublas.cublasAlloc(size, Sizeof.FLOAT, d_C);

        JCublas.cublasSetVector(size, Sizeof.FLOAT, Pointer.to(h_A), 1, d_A, 1);
        JCublas.cublasSetVector(size, Sizeof.FLOAT, Pointer.to(h_B), 1, d_B, 1);

        float alpha = 1.0f;
        float beta = 0.0f;
        final int WARMUP_ITERATIONS = 100;

        // Прогрев
        for (int i = 0; i < WARMUP_ITERATIONS; i++) {
            JCublas.cublasSgemm(
                    'n', 'n',
                    N, N, N,
                    alpha,
                    d_A, N,
                    d_B, N,
                    beta,
                    d_C, N
            );
        }
        JCuda.cudaDeviceSynchronize();

        // Измерение чистого GPU времени
        int iterations = 10000;
        cudaEvent_t start = new cudaEvent_t();
        cudaEvent_t stop = new cudaEvent_t();

        cudaEventCreate(start);
        cudaEventCreate(stop);

        cudaEventRecord(start, null);

        for (int i = 0; i < iterations; i++) {
            JCublas.cublasSgemm(
                    'n', 'n',
                    N, N, N,
                    alpha,
                    d_A, N,
                    d_B, N,
                    beta,
                    d_C, N
            );
        }

        cudaEventRecord(stop, null);
        cudaEventSynchronize(stop);

        float[] elapsedTime = {0.0f};
        cudaEventElapsedTime(elapsedTime, start, stop);

        float avgTime = elapsedTime[0] / iterations;

        System.out.println("Avg time: " + avgTime + " ms");

        // Копирование результата
        JCublas.cublasGetVector(size, Sizeof.FLOAT, d_C, 1, Pointer.to(h_C), 1);

        // Очистка памяти
        JCublas.cublasFree(d_A);
        JCublas.cublasFree(d_B);
        JCublas.cublasFree(d_C);

        JCublas.cublasShutdown();
    }
}