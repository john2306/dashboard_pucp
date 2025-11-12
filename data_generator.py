import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Configurar semilla para reproducibilidad
np.random.seed(42)
random.seed(42)

# Parámetros
n_estudiantes = 500
fecha_inicio = datetime(2024, 1, 1)

# 1. TABLA: Estudiantes
print("Generando tabla de Estudiantes...")

estudiantes = pd.DataFrame({
    'ID_Estudiante': range(1, n_estudiantes + 1),
    'Nombre': [f'Estudiante_{i}' for i in range(1, n_estudiantes + 1)],
    'Edad': np.random.randint(17, 35, n_estudiantes),
    'Genero': np.random.choice(['M', 'F', 'Otro'], n_estudiantes, p=[0.48, 0.48, 0.04]),
    'Programa': np.random.choice(['Ingeniería', 'Administración', 'Medicina', 'Derecho', 'Psicología'], 
                                 n_estudiantes, p=[0.25, 0.20, 0.15, 0.20, 0.20]),
    'Semestre_Actual': np.random.randint(1, 11, n_estudiantes),
    'Fecha_Ingreso': [fecha_inicio - timedelta(days=random.randint(0, 1095)) for _ in range(n_estudiantes)],
    'Estado': np.random.choice(['Activo', 'Desertor', 'Graduado'], n_estudiantes, p=[0.70, 0.20, 0.10])
})

# 2. TABLA: Características Socioeconómicas
print("Generando características socioeconómicas...")

socioeconomico = pd.DataFrame({
    'ID_Estudiante': range(1, n_estudiantes + 1),
    'Estrato': np.random.choice([1, 2, 3, 4, 5, 6], n_estudiantes, p=[0.15, 0.25, 0.30, 0.15, 0.10, 0.05]),
    'Ingreso_Familiar': np.random.lognormal(14, 0.8, n_estudiantes).astype(int),
    'Distancia_Casa_Universidad_KM': np.random.gamma(5, 3, n_estudiantes).round(1),
    'Tipo_Vivienda': np.random.choice(['Propia', 'Arriendo', 'Familiar'], n_estudiantes, p=[0.35, 0.45, 0.20]),
    'Trabaja': np.random.choice(['Si', 'No'], n_estudiantes, p=[0.40, 0.60]),
    'Horas_Trabajo_Semana': np.where(np.random.choice([True, False], n_estudiantes, p=[0.40, 0.60]),
                                     np.random.randint(10, 45, n_estudiantes), 0),
    'Tiene_Beca': np.random.choice(['Si', 'No'], n_estudiantes, p=[0.30, 0.70]),
    'Porcentaje_Beca': np.where(np.random.choice([True, False], n_estudiantes, p=[0.30, 0.70]),
                                np.random.choice([25, 50, 75, 100], n_estudiantes), 0),
    'Apoyo_Familiar': np.random.choice(['Alto', 'Medio', 'Bajo'], n_estudiantes, p=[0.40, 0.35, 0.25])
})

# 3. TABLA: Rendimiento Académico
print("Generando rendimiento académico...")

rendimiento = pd.DataFrame({
    'ID_Estudiante': range(1, n_estudiantes + 1),
    'Promedio_Acumulado': np.random.normal(3.5, 0.6, n_estudiantes).clip(1.5, 5.0).round(2),
    'Creditos_Aprobados': np.random.randint(10, 150, n_estudiantes),
    'Creditos_Perdidos': np.random.randint(0, 30, n_estudiantes),
    'Porcentaje_Asistencia': np.random.normal(80, 15, n_estudiantes).clip(30, 100).round(1),
    'Materias_Cursando': np.random.randint(3, 7, n_estudiantes),
    'Veces_Reprobado_Materia': np.random.choice([0, 1, 2, 3, 4], n_estudiantes, p=[0.50, 0.25, 0.15, 0.07, 0.03])
})

# 4. TABLA: Interacciones y Comportamiento
print("Generando interacciones...")

interacciones = pd.DataFrame({
    'ID_Estudiante': range(1, n_estudiantes + 1),
    'Visitas_Biblioteca_Mes': np.random.poisson(8, n_estudiantes),
    'Accesos_Plataforma_Semana': np.random.poisson(15, n_estudiantes),
    'Participacion_Actividades': np.random.choice(['Alta', 'Media', 'Baja'], n_estudiantes, p=[0.25, 0.45, 0.30]),
    'Uso_Tutorías': np.random.choice(['Frecuente', 'Ocasional', 'Nunca'], n_estudiantes, p=[0.20, 0.40, 0.40]),
    'Alertas_Tempranas': np.random.randint(0, 6, n_estudiantes),
    'Ultima_Interaccion_Dias': np.random.randint(1, 90, n_estudiantes)
})

# 5. TABLA: Predicciones del Modelo
print("Generando predicciones del modelo...")

# Crear probabilidades correlacionadas con factores de riesgo
def calcular_prob_desercion(row):
    prob = 0.15  # Base
    
    # Factores académicos
    if row['Promedio_Acumulado'] < 3.0:
        prob += 0.25
    if row['Porcentaje_Asistencia'] < 70:
        prob += 0.20
    if row['Veces_Reprobado_Materia'] > 1:
        prob += 0.15
    
    # Factores socioeconómicos
    soc = socioeconomico[socioeconomico['ID_Estudiante'] == row['ID_Estudiante']].iloc[0]
    if soc['Estrato'] <= 2:
        prob += 0.10
    if soc['Horas_Trabajo_Semana'] > 30:
        prob += 0.15
    if soc['Porcentaje_Beca'] == 0:
        prob += 0.08
    
    # Factores de interacción
    inter = interacciones[interacciones['ID_Estudiante'] == row['ID_Estudiante']].iloc[0]
    if inter['Alertas_Tempranas'] > 3:
        prob += 0.20
    if inter['Accesos_Plataforma_Semana'] < 5:
        prob += 0.15
    
    return min(prob + np.random.normal(0, 0.05), 0.95)

# Merge temporal para calcular probabilidades
temp_df = estudiantes.merge(rendimiento, on='ID_Estudiante')

predicciones = pd.DataFrame({
    'ID_Estudiante': range(1, n_estudiantes + 1),
    'Fecha_Prediccion': datetime.now(),
    'Probabilidad_Desercion': [calcular_prob_desercion(temp_df.iloc[i]) for i in range(n_estudiantes)]
})

predicciones['Probabilidad_Desercion'] = predicciones['Probabilidad_Desercion'].clip(0.05, 0.95).round(3)
predicciones['Categoria_Riesgo'] = pd.cut(predicciones['Probabilidad_Desercion'], 
                                          bins=[0, 0.3, 0.6, 1.0], 
                                          labels=['Bajo', 'Medio', 'Alto'])
predicciones['Prediccion'] = (predicciones['Probabilidad_Desercion'] > 0.5).map({True: 'En Riesgo', False: 'Estable'})

# 6. TABLA: Importancia de Variables (SHAP simulado)
print("Generando valores SHAP...")

shap_values = []
for id_est in range(1, n_estudiantes + 1):
    shap_values.append({
        'ID_Estudiante': id_est,
        'SHAP_Promedio': np.random.uniform(-0.3, 0.3),
        'SHAP_Asistencia': np.random.uniform(-0.25, 0.25),
        'SHAP_Creditos_Perdidos': np.random.uniform(-0.2, 0.4),
        'SHAP_Estrato': np.random.uniform(-0.15, 0.20),
        'SHAP_Trabajo': np.random.uniform(-0.1, 0.3),
        'SHAP_Alertas': np.random.uniform(-0.1, 0.35),
        'SHAP_Accesos_Plataforma': np.random.uniform(-0.2, 0.15),
        'SHAP_Beca': np.random.uniform(-0.25, 0.1)
    })

shap_df = pd.DataFrame(shap_values)

# 7. TABLA: Métricas del Modelo
print("Generando métricas del modelo...")

metricas = pd.DataFrame({
    'Metrica': ['Precisión', 'Recall', 'F1-Score', 'Accuracy', 'AUC-ROC'],
    'Valor_General': [0.82, 0.78, 0.80, 0.85, 0.88],
    'Hombres': [0.83, 0.77, 0.80, 0.85, 0.87],
    'Mujeres': [0.81, 0.79, 0.80, 0.84, 0.89],
    'Estrato_Bajo': [0.79, 0.81, 0.80, 0.82, 0.86],
    'Estrato_Alto': [0.85, 0.74, 0.79, 0.87, 0.90]
})

# 8. TABLA: Matriz de Confusión
print("Generando matriz de confusión...")

confusion = pd.DataFrame({
    'Real': ['No Deserta', 'No Deserta', 'Deserta', 'Deserta'],
    'Predicho': ['No Deserta', 'Deserta', 'No Deserta', 'Deserta'],
    'Cantidad': [320, 40, 30, 110]
})

# 9. TABLA: Acciones y Seguimiento
print("Generando tabla de acciones...")

estudiantes_riesgo = predicciones[predicciones['Categoria_Riesgo'].isin(['Medio', 'Alto'])]['ID_Estudiante'].tolist()

acciones = pd.DataFrame({
    'ID_Accion': range(1, len(estudiantes_riesgo) + 1),
    'ID_Estudiante': estudiantes_riesgo,
    'Fecha_Accion': [datetime.now() - timedelta(days=random.randint(1, 60)) for _ in estudiantes_riesgo],
    'Tipo_Intervencion': np.random.choice(['Tutoría Académica', 'Consejería', 'Apoyo Financiero', 
                                          'Mentoring', 'Seguimiento Psicológico'], 
                                         len(estudiantes_riesgo)),
    'Estado_Intervencion': np.random.choice(['Programada', 'En Proceso', 'Completada', 'Cancelada'], 
                                           len(estudiantes_riesgo), p=[0.25, 0.30, 0.40, 0.05]),
    'Responsable': np.random.choice(['Coordinador A', 'Tutor B', 'Psicólogo C', 'Bienestar D'], 
                                   len(estudiantes_riesgo)),
    'Notas': ['Seguimiento requerido' if random.random() > 0.7 else '' for _ in estudiantes_riesgo]
})

# 10. TABLA: Histórico de Monitoreo
print("Generando histórico de monitoreo...")

historico = []
for id_est in random.sample(range(1, n_estudiantes + 1), 200):
    for mes in range(1, 7):
        historico.append({
            'ID_Estudiante': id_est,
            'Fecha': datetime(2024, mes, 1),
            'Probabilidad_Desercion': max(0.05, min(0.95, np.random.normal(0.4, 0.2))),
            'Promedio_Periodo': np.random.normal(3.5, 0.5),
            'Asistencia_Periodo': np.random.normal(80, 10)
        })

historico_df = pd.DataFrame(historico)

# Guardar todos los archivos
print("\nGuardando archivos CSV...")

estudiantes.to_csv('estudiantes.csv', index=False, encoding='utf-8-sig')
socioeconomico.to_csv('socioeconomico.csv', index=False, encoding='utf-8-sig')
rendimiento.to_csv('rendimiento_academico.csv', index=False, encoding='utf-8-sig')
interacciones.to_csv('interacciones.csv', index=False, encoding='utf-8-sig')
predicciones.to_csv('predicciones_modelo.csv', index=False, encoding='utf-8-sig')
shap_df.to_csv('shap_values.csv', index=False, encoding='utf-8-sig')
metricas.to_csv('metricas_modelo.csv', index=False, encoding='utf-8-sig')
confusion.to_csv('matriz_confusion.csv', index=False, encoding='utf-8-sig')
acciones.to_csv('acciones_intervencion.csv', index=False, encoding='utf-8-sig')
historico_df.to_csv('historico_monitoreo.csv', index=False, encoding='utf-8-sig')

print("\n✅ Archivos generados exitosamente:")
print(f"   - estudiantes.csv ({len(estudiantes)} registros)")
print(f"   - socioeconomico.csv ({len(socioeconomico)} registros)")
print(f"   - rendimiento_academico.csv ({len(rendimiento)} registros)")
print(f"   - interacciones.csv ({len(interacciones)} registros)")
print(f"   - predicciones_modelo.csv ({len(predicciones)} registros)")
print(f"   - shap_values.csv ({len(shap_df)} registros)")
print(f"   - metricas_modelo.csv ({len(metricas)} registros)")
print(f"   - matriz_confusion.csv ({len(confusion)} registros)")
print(f"   - acciones_intervencion.csv ({len(acciones)} registros)")
print(f"   - historico_monitoreo.csv ({len(historico_df)} registros)")

# Mostrar estadísticas resumidas
print("\n📊 Estadísticas resumidas:")
print(f"Total estudiantes: {n_estudiantes}")
print(f"En riesgo alto: {len(predicciones[predicciones['Categoria_Riesgo'] == 'Alto'])}")
print(f"En riesgo medio: {len(predicciones[predicciones['Categoria_Riesgo'] == 'Medio'])}")
print(f"Riesgo bajo: {len(predicciones[predicciones['Categoria_Riesgo'] == 'Bajo'])}")
print(f"Acciones programadas: {len(acciones)}")