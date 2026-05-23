// Incluye las bibliotecas estándar necesarias para la entrada/salida, funciones matemáticas y OpenMP
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

// Función que integra la función sin(x) en un rango especificado usando la regla del trapecio
double integrate_range(double start, double end, int num_points) {
    // Calcula el tamaño del paso entre los puntos
    double step = (end - start) / (num_points - 1);
    // Inicializa el área acumulada a 0
    double area = 0.0;

    // Bucle para calcular el área usando la regla del trapecio
    for (int i = 0; i < num_points - 1; ++i) {
        // Calcula los puntos x1 y x2 en el intervalo actual
        double x1 = start + i * step;
        double x2 = start + (i + 1) * step;
        // Suma el área del trapecio formado por x1 y x2 a la acumulación total
        area += 0.5 * (sin(x1) + sin(x2)) * step;
    }

    // Devuelve el área total calculada
    return area;
}

// Función que paraleliza la integración numérica sobre múltiples subintervalos
double parallel_integrate(double a, double b, int num_intervals, int num_threads) {
    // Calcula el tamaño de cada subintervalo
    double step = (b - a) / num_intervals;
    // Inicializa el área total acumulada a 0
    double total_area = 0.0;

    // Directiva OpenMP para paralelizar el bucle for
    // reduction(+:total_area) asegura que total_area se acumule correctamente entre los hilos
    // num_threads(num_threads) especifica el número de hilos a usar
    #pragma omp parallel for reduction(+:total_area) num_threads(num_threads)
    for (int i = 0; i < num_intervals; ++i) {
        // Calcula los límites del subintervalo actual
        double start = a + i * step;
        double end = a + (i + 1) * step;
        // Calcula el area en el subintervalo actual y la suma a la acumulación total
        total_area += integrate_range(start, end, 1000);
    }

    // Devuelve el área total calculada
    return total_area;
}

int main() {
    // Define los límites del intervalo de integración
    double a = 0;
    double b = M_PI;
    // Define el número de subintervalos y el número de hilos a usar
    int num_intervals = 10000;
    int num_threads = 8;

    // Registra el tiempo de inicio antes de la integración
    double start_time = omp_get_wtime();
    // Llama a parallel_integrate para realizar la integración en paralelo
    double result = parallel_integrate(a, b, num_intervals, num_threads);
    // Registra el tiempo de finalización después de la integración
    double end_time = omp_get_wtime();

    // Calcula el tiempo de ejecución total
    double execution_time = end_time - start_time;

    // Muestra el resultado de la integración y el tiempo de ejecución
    printf("Resultado de la integración: %f\n", result);
    printf("Tiempo de ejecución con OpenMP: %f segundos\n", execution_time);

    return 0;
}
