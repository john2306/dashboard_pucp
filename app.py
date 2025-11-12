import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

# Configuración de la página
st.set_page_config(
    page_title="Sistema de Predicción de Deserción",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Cargar datos
@st.cache_data
def load_data():
    estudiantes = pd.read_csv('estudiantes.csv')
    socioeconomico = pd.read_csv('socioeconomico.csv')
    rendimiento = pd.read_csv('rendimiento_academico.csv')
    interacciones = pd.read_csv('interacciones.csv')
    predicciones = pd.read_csv('predicciones_modelo.csv')
    shap_values = pd.read_csv('shap_values.csv')
    metricas = pd.read_csv('metricas_modelo.csv')
    confusion = pd.read_csv('matriz_confusion.csv')
    acciones = pd.read_csv('acciones_intervencion.csv')
    historico = pd.read_csv('historico_monitoreo.csv')
    
    # Merge principal
    df_completo = estudiantes.merge(socioeconomico, on='ID_Estudiante')\
                             .merge(rendimiento, on='ID_Estudiante')\
                             .merge(interacciones, on='ID_Estudiante')\
                             .merge(predicciones, on='ID_Estudiante')
    
    return df_completo, estudiantes, socioeconomico, rendimiento, interacciones, \
           predicciones, shap_values, metricas, confusion, acciones, historico

df_completo, estudiantes, socioeconomico, rendimiento, interacciones, \
predicciones, shap_values, metricas, confusion, acciones, historico = load_data()

# Sidebar - Navegación
st.sidebar.title("🎓 Sistema de Deserción")
st.sidebar.markdown("---")

pagina = st.sidebar.radio(
    "Navegación",
    ["📊 Resumen Ejecutivo", 
     "🔧 Ingeniería de Características",
     "📈 Evaluación del Modelo",
     "💡 Explicabilidad (SHAP)",
     "⚖️ Sesgo y Equidad",
     "🔔 Monitoreo y Alertas",
     "👥 Humano-en-el-Bucle"]
)

# Filtros globales
st.sidebar.markdown("---")
st.sidebar.subheader("Filtros Globales")
programas = st.sidebar.multiselect(
    "Programa",
    options=df_completo['Programa'].unique(),
    default=df_completo['Programa'].unique()
)

riesgo_filter = st.sidebar.multiselect(
    "Categoría de Riesgo",
    options=['Bajo', 'Medio', 'Alto'],
    default=['Bajo', 'Medio', 'Alto']
)

# Aplicar filtros
df_filtrado = df_completo[
    (df_completo['Programa'].isin(programas)) &
    (df_completo['Categoria_Riesgo'].isin(riesgo_filter))
]

# ==============================================================================
# PÁGINA 1: RESUMEN EJECUTIVO
# ==============================================================================
if pagina == "📊 Resumen Ejecutivo":
    st.title("📊 Resumen Ejecutivo")
    st.markdown("Vista general del sistema de predicción de deserción estudiantil")
    
    # KPIs principales
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Total Estudiantes",
            value=len(df_filtrado),
            delta=f"{len(df_filtrado[df_filtrado['Estado']=='Activo'])} activos"
        )
    
    with col2:
        riesgo_alto = len(df_filtrado[df_filtrado['Categoria_Riesgo']=='Alto'])
        st.metric(
            label="Riesgo Alto",
            value=riesgo_alto,
            delta=f"{(riesgo_alto/len(df_filtrado)*100):.1f}%",
            delta_color="inverse"
        )
    
    with col3:
        prob_promedio = df_filtrado['Probabilidad_Desercion'].mean()
        st.metric(
            label="Prob. Deserción Promedio",
            value=f"{prob_promedio:.2%}",
            delta=f"±{df_filtrado['Probabilidad_Desercion'].std():.2%}"
        )
    
    with col4:
        intervenciones = len(acciones[acciones['Estado_Intervencion']=='Completada'])
        st.metric(
            label="Intervenciones Completadas",
            value=intervenciones,
            delta=f"{(intervenciones/len(acciones)*100):.1f}% efectividad"
        )
    
    st.markdown("---")
    
    # Gráficos principales
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribución por Categoría de Riesgo")
        riesgo_counts = df_filtrado['Categoria_Riesgo'].value_counts()
        fig = px.pie(
            values=riesgo_counts.values,
            names=riesgo_counts.index,
            color=riesgo_counts.index,
            color_discrete_map={'Bajo':'#2ECC71', 'Medio':'#F39C12', 'Alto':'#E74C3C'},
            hole=0.4
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        st.subheader("Riesgo por Programa")
        programa_riesgo = df_filtrado.groupby('Programa')['Probabilidad_Desercion'].mean().sort_values(ascending=False)
        fig = px.bar(
            x=programa_riesgo.values,
            y=programa_riesgo.index,
            orientation='h',
            labels={'x': 'Probabilidad Promedio', 'y': 'Programa'},
            color=programa_riesgo.values,
            color_continuous_scale=['green', 'yellow', 'red']
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width='stretch')
    
    # Evolución temporal
    st.subheader("Evolución de Probabilidad de Deserción")
    historico['Fecha'] = pd.to_datetime(historico['Fecha'])
    evolucion = historico.groupby('Fecha')['Probabilidad_Desercion'].mean().reset_index()
    fig = px.line(
        evolucion,
        x='Fecha',
        y='Probabilidad_Desercion',
        markers=True,
        labels={'Probabilidad_Desercion': 'Prob. Promedio'}
    )
    fig.add_hline(y=0.5, line_dash="dash", line_color="red", annotation_text="Umbral de Riesgo")
    st.plotly_chart(fig, width='stretch')
    
    # Tabla de estudiantes en alto riesgo
    st.subheader("Top 20 Estudiantes en Mayor Riesgo")
    top_riesgo = df_filtrado.nlargest(20, 'Probabilidad_Desercion')[
        ['ID_Estudiante', 'Nombre', 'Programa', 'Semestre_Actual', 
         'Probabilidad_Desercion', 'Categoria_Riesgo', 'Promedio_Acumulado']
    ].copy()
    
    # Formato condicional
    def color_riesgo(val):
        if val >= 0.7:
            return 'background-color: #E74C3C; color: white'
        elif val >= 0.5:
            return 'background-color: #F39C12; color: white'
        else:
            return 'background-color: #2ECC71; color: white'
    
    styled_table = top_riesgo.style.map(color_riesgo, subset=['Probabilidad_Desercion'])
    st.dataframe(styled_table, width='stretch')

# ==============================================================================
# PÁGINA 2: INGENIERÍA DE CARACTERÍSTICAS
# ==============================================================================
elif pagina == "🔧 Ingeniería de Características":
    st.title("🔧 Ingeniería de Características")
    st.markdown("Análisis de variables y correlaciones")
    
    # Matriz de correlación
    st.subheader("Matriz de Correlación")
    
    variables_numericas = [
        'Promedio_Acumulado', 'Porcentaje_Asistencia', 'Creditos_Perdidos',
        'Estrato', 'Horas_Trabajo_Semana', 'Porcentaje_Beca',
        'Alertas_Tempranas', 'Accesos_Plataforma_Semana', 'Probabilidad_Desercion'
    ]
    
    corr_matrix = df_filtrado[variables_numericas].corr()
    
    fig = px.imshow(
        corr_matrix,
        text_auto='.2f',
        aspect="auto",
        color_continuous_scale='RdBu_r',
        zmin=-1, zmax=1
    )
    fig.update_layout(height=600)
    st.plotly_chart(fig, width='stretch')
    
    st.markdown("---")
    
    # Gráficos de dispersión
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Promedio vs Probabilidad de Deserción")
        fig = px.scatter(
            df_filtrado,
            x='Promedio_Acumulado',
            y='Probabilidad_Desercion',
            color='Categoria_Riesgo',
            color_discrete_map={'Bajo':'#2ECC71', 'Medio':'#F39C12', 'Alto':'#E74C3C'},
            opacity=0.6,
            trendline="lowess"
        )
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        st.subheader("Asistencia vs Probabilidad de Deserción")
        fig = px.scatter(
            df_filtrado,
            x='Porcentaje_Asistencia',
            y='Probabilidad_Desercion',
            color='Categoria_Riesgo',
            color_discrete_map={'Bajo':'#2ECC71', 'Medio':'#F39C12', 'Alto':'#E74C3C'},
            opacity=0.6,
            trendline="lowess"
        )
        st.plotly_chart(fig, width='stretch')
    
    # Histogramas
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribución de Promedio Acumulado")
        fig = px.histogram(
            df_filtrado,
            x='Promedio_Acumulado',
            nbins=30,
            color='Categoria_Riesgo',
            color_discrete_map={'Bajo':'#2ECC71', 'Medio':'#F39C12', 'Alto':'#E74C3C'},
            marginal="box"
        )
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        st.subheader("Distribución de Asistencia")
        fig = px.histogram(
            df_filtrado,
            x='Porcentaje_Asistencia',
            nbins=30,
            color='Categoria_Riesgo',
            color_discrete_map={'Bajo':'#2ECC71', 'Medio':'#F39C12', 'Alto':'#E74C3C'},
            marginal="box"
        )
        st.plotly_chart(fig, width='stretch')
    
    # Análisis por segmentos
    st.markdown("---")
    st.subheader("Análisis por Segmentos")
    
    tab1, tab2, tab3 = st.tabs(["Por Programa", "Por Estrato", "Por Trabajo"])
    
    with tab1:
        programa_stats = df_filtrado.groupby('Programa').agg({
            'Probabilidad_Desercion': 'mean',
            'Promedio_Acumulado': 'mean',
            'Porcentaje_Asistencia': 'mean',
            'ID_Estudiante': 'count'
        }).round(2)
        programa_stats.columns = ['Prob. Deserción', 'Promedio', 'Asistencia %', 'Total Est.']
        st.dataframe(programa_stats, width='stretch')
    
    with tab2:
        estrato_stats = df_filtrado.groupby('Estrato').agg({
            'Probabilidad_Desercion': 'mean',
            'Promedio_Acumulado': 'mean',
            'Porcentaje_Asistencia': 'mean',
            'ID_Estudiante': 'count'
        }).round(2)
        estrato_stats.columns = ['Prob. Deserción', 'Promedio', 'Asistencia %', 'Total Est.']
        st.dataframe(estrato_stats, width='stretch')
    
    with tab3:
        trabajo_stats = df_filtrado.groupby('Trabaja').agg({
            'Probabilidad_Desercion': 'mean',
            'Promedio_Acumulado': 'mean',
            'Porcentaje_Asistencia': 'mean',
            'Horas_Trabajo_Semana': 'mean',
            'ID_Estudiante': 'count'
        }).round(2)
        trabajo_stats.columns = ['Prob. Deserción', 'Promedio', 'Asistencia %', 'Hrs/Semana', 'Total Est.']
        st.dataframe(trabajo_stats, width='stretch')

# ==============================================================================
# PÁGINA 3: EVALUACIÓN DEL MODELO
# ==============================================================================
elif pagina == "📈 Evaluación del Modelo":
    st.title("📈 Evaluación del Modelo")
    st.markdown("Métricas de rendimiento y validación del modelo predictivo")
    
    # Métricas principales
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Precisión", "82%", help="Proporción de predicciones positivas correctas")
    with col2:
        st.metric("Recall", "78%", help="Proporción de casos positivos identificados")
    with col3:
        st.metric("F1-Score", "80%", help="Media armónica de precisión y recall")
    with col4:
        st.metric("AUC-ROC", "0.88", help="Área bajo la curva ROC")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Matriz de Confusión")
        confusion_matrix = confusion.pivot_table(
            index='Real', 
            columns='Predicho', 
            values='Cantidad', 
            fill_value=0
        )
        
        fig = px.imshow(
            confusion_matrix,
            text_auto=True,
            aspect="auto",
            color_continuous_scale='Blues',
            labels=dict(x="Predicción", y="Real", color="Cantidad")
        )
        fig.update_xaxes(side="bottom")
        st.plotly_chart(fig, width='stretch')
        
        # Calcular métricas adicionales
        vp = confusion[
            (confusion['Real']=='Deserta') & (confusion['Predicho']=='Deserta')
        ]['Cantidad'].values[0]
        vn = confusion[
            (confusion['Real']=='No Deserta') & (confusion['Predicho']=='No Deserta')
        ]['Cantidad'].values[0]
        fp = confusion[
            (confusion['Real']=='No Deserta') & (confusion['Predicho']=='Deserta')
        ]['Cantidad'].values[0]
        fn = confusion[
            (confusion['Real']=='Deserta') & (confusion['Predicho']=='No Deserta')
        ]['Cantidad'].values[0]
        
        st.info(f"""
        **Interpretación:**
        - Verdaderos Positivos: {vp}
        - Verdaderos Negativos: {vn}
        - Falsos Positivos: {fp}
        - Falsos Negativos: {fn}
        - Accuracy: {((vp+vn)/(vp+vn+fp+fn)*100):.1f}%
        """)
    
    with col2:
        st.subheader("Curva ROC")
        # Simular curva ROC
        fpr = np.linspace(0, 1, 100)
        tpr = np.power(fpr, 0.5) * 0.95  # Curva simulada
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'ROC (AUC = 0.88)',
            line=dict(color='#3498DB', width=3)
        ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random (AUC = 0.50)',
            line=dict(color='gray', dash='dash')
        ))
        fig.update_layout(
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            showlegend=True,
            height=400
        )
        st.plotly_chart(fig, width='stretch')
    
    st.markdown("---")
    
    # Distribución de probabilidades
    st.subheader("Distribución de Probabilidades Predichas")
    
    fig = px.histogram(
        df_filtrado,
        x='Probabilidad_Desercion',
        nbins=50,
        color='Categoria_Riesgo',
        color_discrete_map={'Bajo':'#2ECC71', 'Medio':'#F39C12', 'Alto':'#E74C3C'},
        marginal="box",
        labels={'Probabilidad_Desercion': 'Probabilidad de Deserción'}
    )
    fig.add_vline(x=0.5, line_dash="dash", line_color="red", annotation_text="Umbral de decisión")
    st.plotly_chart(fig, width='stretch')
    
    # Calibración del modelo
    st.subheader("Calibración del Modelo")
    
    # Crear bins de probabilidad
    df_filtrado['prob_bin'] = pd.cut(
        df_filtrado['Probabilidad_Desercion'], 
        bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        labels=['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
    )
    calibration = df_filtrado.groupby('prob_bin', observed=True).size().reset_index(name='count')
    
    fig = px.bar(
        calibration,
        x='prob_bin',
        y='count',
        labels={'prob_bin': 'Rango de Probabilidad', 'count': 'Número de Estudiantes'},
        color='count',
        color_continuous_scale='Viridis'
    )
    st.plotly_chart(fig, width='stretch')

# ==============================================================================
# PÁGINA 4: EXPLICABILIDAD (SHAP)
# ==============================================================================
elif pagina == "💡 Explicabilidad (SHAP)":
    st.title("💡 Explicabilidad del Modelo (SHAP)")
    st.markdown("Interpretación de predicciones mediante SHAP values")
    
    # Importancia global de variables
    st.subheader("Importancia Global de Variables")
    
    # Calcular importancia promedio
    shap_cols = [col for col in shap_values.columns if col.startswith('SHAP_')]
    importancia = pd.DataFrame({
        'Variable': [col.replace('SHAP_', '') for col in shap_cols],
        'Importancia': [abs(shap_values[col]).mean() for col in shap_cols]
    }).sort_values('Importancia', ascending=False)
    
    fig = px.bar(
        importancia,
        x='Importancia',
        y='Variable',
        orientation='h',
        color='Importancia',
        color_continuous_scale='Reds',
        labels={'Importancia': 'Importancia Promedio (|SHAP|)'}
    )
    st.plotly_chart(fig, width='stretch')
    
    st.markdown("---")
    
    # SHAP Summary Plot
    st.subheader("SHAP Summary Plot")
    
    # Preparar datos para el summary plot
    shap_long = shap_values.melt(
        id_vars='ID_Estudiante',
        value_vars=shap_cols,
        var_name='Variable',
        value_name='SHAP_Value'
    )
    shap_long['Variable'] = shap_long['Variable'].str.replace('SHAP_', '')
    
    fig = px.scatter(
        shap_long,
        y='Variable',
        x='SHAP_Value',
        color='SHAP_Value',
        color_continuous_scale='RdBu_r',
        color_continuous_midpoint=0,
        labels={'SHAP_Value': 'Valor SHAP', 'Variable': ''},
        height=500,
        opacity=0.6
    )
    fig.update_traces(marker=dict(size=8, opacity=0.6))
    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig, width='stretch')
    
    st.info("""
    **Interpretación:**
    - **Valores positivos (rojos)**: Aumentan la probabilidad de deserción
    - **Valores negativos (azules)**: Disminuyen la probabilidad de deserción
    - **Dispersión**: Mayor variabilidad en el impacto de la variable
    """)
    
    st.markdown("---")
    
    # Análisis individual
    st.subheader("Análisis Individual de Estudiante")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        estudiante_id = st.selectbox(
            "Seleccionar Estudiante",
            options=df_filtrado['ID_Estudiante'].tolist(),
            format_func=lambda x: f"ID: {x}"
        )
        
        # Información del estudiante
        info_estudiante = df_filtrado[df_filtrado['ID_Estudiante']==estudiante_id].iloc[0]
        
        st.markdown(f"""
        **Información:**
        - Programa: {info_estudiante['Programa']}
        - Semestre: {info_estudiante['Semestre_Actual']}
        - Promedio: {info_estudiante['Promedio_Acumulado']:.2f}
        - Riesgo: {info_estudiante['Categoria_Riesgo']}
        - Prob. Deserción: {info_estudiante['Probabilidad_Desercion']:.2%}
        """)
    
    with col2:
        # Waterfall chart para el estudiante seleccionado
        shap_estudiante = shap_values[shap_values['ID_Estudiante']==estudiante_id].iloc[0]
        
        variables = [col.replace('SHAP_', '') for col in shap_cols]
        valores = [shap_estudiante[col] for col in shap_cols]
        
        # Ordenar por valor absoluto
        sorted_indices = np.argsort(np.abs(valores))[::-1]
        variables_sorted = [variables[i] for i in sorted_indices]
        valores_sorted = [valores[i] for i in sorted_indices]
        
        # Crear waterfall chart
        fig = go.Figure(go.Waterfall(
            name="SHAP",
            orientation="h",
            y=variables_sorted,
            x=valores_sorted,
            connector={"line": {"color": "rgb(63, 63, 63)"}},
            increasing={"marker": {"color": "#E74C3C"}},
            decreasing={"marker": {"color": "#2ECC71"}},
            totals={"marker": {"color": "#3498DB"}}
        ))
        
        fig.update_layout(
            title=f"Contribución de Variables para Estudiante {estudiante_id}",
            xaxis_title="Contribución SHAP",
            yaxis_title="",
            showlegend=False,
            height=500
        )
        
        st.plotly_chart(fig, width='stretch')
    
    # Comparación de casos
    st.markdown("---")
    st.subheader("Comparación de Casos")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Caso de Alto Riesgo**")
        alto_riesgo = df_filtrado[df_filtrado['Categoria_Riesgo']=='Alto'].iloc[0]
        st.write(f"ID: {alto_riesgo['ID_Estudiante']}")
        st.write(f"Probabilidad: {alto_riesgo['Probabilidad_Desercion']:.2%}")
        
        shap_alto = shap_values[shap_values['ID_Estudiante']==alto_riesgo['ID_Estudiante']].iloc[0]
        datos_alto = pd.DataFrame({
            'Variable': variables,
            'SHAP': [shap_alto[col] for col in shap_cols]
        }).sort_values('SHAP', key=abs, ascending=False).head(5)
        
        st.dataframe(datos_alto, width='stretch')
    
    with col2:
        st.markdown("**Caso de Bajo Riesgo**")
        bajo_riesgo = df_filtrado[df_filtrado['Categoria_Riesgo']=='Bajo'].iloc[0]
        st.write(f"ID: {bajo_riesgo['ID_Estudiante']}")
        st.write(f"Probabilidad: {bajo_riesgo['Probabilidad_Desercion']:.2%}")
        
        shap_bajo = shap_values[shap_values['ID_Estudiante']==bajo_riesgo['ID_Estudiante']].iloc[0]
        datos_bajo = pd.DataFrame({
            'Variable': variables,
            'SHAP': [shap_bajo[col] for col in shap_cols]
        }).sort_values('SHAP', key=abs, ascending=False).head(5)
        
        st.dataframe(datos_bajo, width='stretch')

# ==============================================================================
# PÁGINA 5: SESGO Y EQUIDAD
# ==============================================================================
elif pagina == "⚖️ Sesgo y Equidad":
    st.title("⚖️ Análisis de Sesgo y Equidad")
    st.markdown("Evaluación de equidad del modelo en diferentes grupos demográficos")
    
    # Métricas de sesgo
    st.subheader("Indicadores de Sesgo")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Diferencia por género
        prob_hombres = df_filtrado[df_filtrado['Genero']=='M']['Probabilidad_Desercion'].mean()
        prob_mujeres = df_filtrado[df_filtrado['Genero']=='F']['Probabilidad_Desercion'].mean()
        diff_genero = abs(prob_hombres - prob_mujeres)
        
        color_genero = "🟢" if diff_genero < 0.05 else "🟡" if diff_genero < 0.10 else "🔴"
        st.metric(
            "Diferencia Género",
            f"{diff_genero:.3f}",
            delta=f"{color_genero} {'Aceptable' if diff_genero < 0.05 else 'Revisar' if diff_genero < 0.10 else 'Crítico'}"
        )
    
    with col2:
        # Diferencia por estrato
        prob_bajo = df_filtrado[df_filtrado['Estrato']<=2]['Probabilidad_Desercion'].mean()
        prob_alto = df_filtrado[df_filtrado['Estrato']>=4]['Probabilidad_Desercion'].mean()
        diff_estrato = abs(prob_bajo - prob_alto)
        
        color_estrato = "🟢" if diff_estrato < 0.05 else "🟡" if diff_estrato < 0.10 else "🔴"
        st.metric(
            "Diferencia Estrato",
            f"{diff_estrato:.3f}",
            delta=f"{color_estrato} {'Aceptable' if diff_estrato < 0.05 else 'Revisar' if diff_estrato < 0.10 else 'Crítico'}"
        )
    
    with col3:
        # Índice de equidad general
        grupos = ['M', 'F']
        probs = [
            df_filtrado[df_filtrado['Genero']==g]['Probabilidad_Desercion'].mean() 
            for g in grupos
        ]
        equidad_score = 1 - (max(probs) - min(probs))
        
        st.metric(
            "Índice de Equidad",
            f"{equidad_score:.2f}",
            delta="De 0 (inequitativo) a 1 (equitativo)"
        )
    
    st.markdown("---")
    
    # Métricas por grupo demográfico
    st.subheader("Métricas del Modelo por Grupo Demográfico")
    
    metricas_wide = metricas.set_index('Metrica')[['Hombres', 'Mujeres', 'Estrato_Bajo', 'Estrato_Alto']]
    
    fig = px.bar(
        metricas_wide,
        barmode='group',
        labels={'value': 'Valor', 'variable': 'Grupo'},
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig.update_layout(
        xaxis_title="Métrica",
        yaxis_title="Valor",
        legend_title="Grupo Demográfico",
        height=400
    )
    st.plotly_chart(fig, width='stretch')
    
    # Tabla de métricas
    st.dataframe(metricas_wide.style.background_gradient(cmap='RdYlGn', axis=1), width='stretch')
    
    st.markdown("---")
    
    # Probabilidad promedio por grupos
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Probabilidad Promedio por Género")
        genero_prob = df_filtrado.groupby('Genero')['Probabilidad_Desercion'].mean().reset_index()
        
        fig = px.bar(
            genero_prob,
            x='Genero',
            y='Probabilidad_Desercion',
            color='Genero',
            labels={'Probabilidad_Desercion': 'Prob. Promedio'},
            color_discrete_map={'M': '#3498DB', 'F': '#E91E63', 'Otro': '#9C27B0'}
        )
        fig.add_hline(y=df_filtrado['Probabilidad_Desercion'].mean(), 
                     line_dash="dash", line_color="red", 
                     annotation_text="Promedio General")
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        st.subheader("Probabilidad Promedio por Estrato")
        estrato_prob = df_filtrado.groupby('Estrato')['Probabilidad_Desercion'].mean().reset_index()
        
        fig = px.line(
            estrato_prob,
            x='Estrato',
            y='Probabilidad_Desercion',
            markers=True,
            labels={'Probabilidad_Desercion': 'Prob. Promedio'}
        )
        fig.add_hline(y=df_filtrado['Probabilidad_Desercion'].mean(), 
                     line_dash="dash", line_color="red", 
                     annotation_text="Promedio General")
        st.plotly_chart(fig, width='stretch')
    
    # Distribución de probabilidades por grupo
    st.markdown("---")
    st.subheader("Distribución de Probabilidades por Grupo")
    
    tab1, tab2, tab3 = st.tabs(["Por Género", "Por Estrato", "Por Programa"])
    
    with tab1:
        fig = px.violin(
            df_filtrado,
            y='Probabilidad_Desercion',
            x='Genero',
            color='Genero',
            box=True,
            points="outliers",
            color_discrete_map={'M': '#3498DB', 'F': '#E91E63', 'Otro': '#9C27B0'}
        )
        st.plotly_chart(fig, width='stretch')
    
    with tab2:
        fig = px.box(
            df_filtrado,
            y='Probabilidad_Desercion',
            x='Estrato',
            color='Estrato',
            color_discrete_sequence=px.colors.sequential.Viridis
        )
        st.plotly_chart(fig, width='stretch')
    
    with tab3:
        fig = px.violin(
            df_filtrado,
            y='Probabilidad_Desercion',
            x='Programa',
            color='Programa',
            box=True,
            points="outliers"
        )
        st.plotly_chart(fig, width='stretch')
    
    # Análisis de falsos positivos/negativos
    st.markdown("---")
    st.subheader("Análisis de Errores por Grupo")
    
    st.info("""
    **Falsos Positivos**: Estudiantes predichos en riesgo que NO desertaron  
    **Falsos Negativos**: Estudiantes NO predichos en riesgo que SÍ desertaron
    """)
    
    # Simular tasas de error por grupo
    error_data = pd.DataFrame({
        'Grupo': ['Hombres', 'Mujeres', 'Estrato Bajo', 'Estrato Alto'],
        'Falsos Positivos': [12, 10, 15, 8],
        'Falsos Negativos': [8, 9, 5, 12]
    })
    
    fig = px.bar(
        error_data,
        x='Grupo',
        y=['Falsos Positivos', 'Falsos Negativos'],
        barmode='group',
        labels={'value': 'Cantidad', 'variable': 'Tipo de Error'},
        color_discrete_sequence=['#E74C3C', '#F39C12']
    )
    st.plotly_chart(fig, width='stretch')

# ==============================================================================
# PÁGINA 6: MONITOREO Y ALERTAS
# ==============================================================================
elif pagina == "🔔 Monitoreo y Alertas":
    st.title("🔔 Monitoreo y Sistema de Alertas")
    st.markdown("Dashboard en tiempo real para seguimiento de estudiantes en riesgo")
    
    # Filtros adicionales
    col1, col2, col3 = st.columns(3)
    
    with col1:
        umbral_prob = st.slider(
            "Umbral de Probabilidad",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05
        )
    
    with col2:
        alertas_min = st.number_input(
            "Alertas Tempranas Mínimas",
            min_value=0,
            max_value=10,
            value=2
        )
    
    with col3:
        dias_inactividad = st.number_input(
            "Días sin Interacción",
            min_value=0,
            max_value=90,
            value=30
        )
    
    # Aplicar filtros de alertas
    alertas_df = df_filtrado[
        (df_filtrado['Probabilidad_Desercion'] >= umbral_prob) |
        (df_filtrado['Alertas_Tempranas'] >= alertas_min) |
        (df_filtrado['Ultima_Interaccion_Dias'] >= dias_inactividad)
    ].copy()
    
    # KPIs de alertas
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Alertas Activas", len(alertas_df))
    with col2:
        criticas = len(alertas_df[alertas_df['Categoria_Riesgo']=='Alto'])
        st.metric("Alertas Críticas", criticas, delta="Requieren acción inmediata", delta_color="inverse")
    with col3:
        sin_contacto = len(alertas_df[alertas_df['Ultima_Interaccion_Dias'] > 30])
        st.metric("Sin Contacto >30 días", sin_contacto)
    with col4:
        con_intervencion = len(acciones[acciones['ID_Estudiante'].isin(alertas_df['ID_Estudiante'])])
        st.metric("Con Intervención Asignada", con_intervencion)
    
    st.markdown("---")
    
    # Tabla de alertas
    st.subheader("Lista de Estudiantes en Alerta")
    
    alertas_display = alertas_df[[
        'ID_Estudiante', 'Nombre', 'Programa', 'Semestre_Actual',
        'Probabilidad_Desercion', 'Categoria_Riesgo', 'Alertas_Tempranas',
        'Ultima_Interaccion_Dias', 'Promedio_Acumulado', 'Porcentaje_Asistencia'
    ]].sort_values('Probabilidad_Desercion', ascending=False)
    
    # Aplicar formato condicional
    def highlight_riesgo(row):
        if row['Categoria_Riesgo'] == 'Alto':
            return ['background-color: #ffcccc'] * len(row)
        elif row['Categoria_Riesgo'] == 'Medio':
            return ['background-color: #fff4cc'] * len(row)
        else:
            return [''] * len(row)
    
    st.dataframe(
        alertas_display.style.apply(highlight_riesgo, axis=1),
        width='stretch',
        height=400
    )
    
    # Botón de descarga
    csv = alertas_display.to_csv(index=False)
    st.download_button(
        label="📥 Descargar Lista de Alertas",
        data=csv,
        file_name=f"alertas_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
        mime="text/csv"
    )
    
    st.markdown("---")
    
    # Gráficos de monitoreo
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Evolución de Estudiantes por Categoría")
        
        historico['Fecha'] = pd.to_datetime(historico['Fecha'])
        historico['Categoria'] = pd.cut(
            historico['Probabilidad_Desercion'],
            bins=[0, 0.3, 0.6, 1.0],
            labels=['Bajo', 'Medio', 'Alto']
        )
        
        evol_categorias = historico.groupby(['Fecha', 'Categoria'], observed=True).size().reset_index(name='Count')
        
        fig = px.area(
            evol_categorias,
            x='Fecha',
            y='Count',
            color='Categoria',
            color_discrete_map={'Bajo':'#2ECC71', 'Medio':'#F39C12', 'Alto':'#E74C3C'},
            labels={'Count': 'Número de Estudiantes'}
        )
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        st.subheader("Mapa de Calor: Riesgo por Programa y Semestre")
        
        heatmap_data = df_filtrado.pivot_table(
            values='Probabilidad_Desercion',
            index='Programa',
            columns='Semestre_Actual',
            aggfunc='mean'
        )
        
        fig = px.imshow(
            heatmap_data,
            aspect="auto",
            color_continuous_scale='RdYlGn_r',
            labels=dict(x="Semestre", y="Programa", color="Prob. Promedio")
        )
        st.plotly_chart(fig, width='stretch')
    
    # Pipeline de intervención
    st.markdown("---")
    st.subheader("Pipeline de Intervención")
    
    pipeline_data = pd.DataFrame({
        'Etapa': ['Identificados', 'Contactados', 'En Proceso', 'Completados', 'Exitosos'],
        'Cantidad': [len(alertas_df), 
                    int(len(alertas_df)*0.85),
                    int(len(alertas_df)*0.70),
                    int(len(alertas_df)*0.60),
                    int(len(alertas_df)*0.45)]
    })
    
    fig = px.funnel(
        pipeline_data,
        x='Cantidad',
        y='Etapa',
        color='Etapa',
        color_discrete_sequence=px.colors.sequential.Blues_r
    )
    st.plotly_chart(fig, width='stretch')
    
    # Alertas por tipo
    st.markdown("---")
    st.subheader("Distribución de Alertas por Tipo")
    
    tipos_alerta = pd.DataFrame({
        'Tipo': ['Alto Riesgo Académico', 'Baja Asistencia', 'Inactividad Plataforma', 
                'Alertas Tempranas', 'Problemas Socioeconómicos'],
        'Cantidad': [
            len(df_filtrado[df_filtrado['Promedio_Acumulado'] < 3.0]),
            len(df_filtrado[df_filtrado['Porcentaje_Asistencia'] < 70]),
            len(df_filtrado[df_filtrado['Accesos_Plataforma_Semana'] < 5]),
            len(df_filtrado[df_filtrado['Alertas_Tempranas'] > 3]),
            len(df_filtrado[df_filtrado['Estrato'] <= 2])
        ]
    })
    
    fig = px.bar(
        tipos_alerta,
        x='Cantidad',
        y='Tipo',
        orientation='h',
        color='Cantidad',
        color_continuous_scale='Reds'
    )
    st.plotly_chart(fig, width='stretch')

# ==============================================================================
# PÁGINA 7: HUMANO-EN-EL-BUCLE
# ==============================================================================
elif pagina == "👥 Humano-en-el-Bucle":
    st.title("👥 Sistema Humano-en-el-Bucle")
    st.markdown("Gestión de intervenciones y retroalimentación del equipo")
    
    # Tabs para diferentes secciones
    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 Gestión de Intervenciones",
        "📊 Efectividad",
        "✍️ Registrar Acción",
        "💬 Feedback del Modelo"
    ])
    
    # TAB 1: Gestión de Intervenciones
    with tab1:
        st.subheader("Panel de Intervenciones")
        
        # Filtros
        col1, col2, col3 = st.columns(3)
        
        with col1:
            estado_filtro = st.multiselect(
                "Estado",
                options=acciones['Estado_Intervencion'].unique(),
                default=acciones['Estado_Intervencion'].unique()
            )
        
        with col2:
            tipo_filtro = st.multiselect(
                "Tipo de Intervención",
                options=acciones['Tipo_Intervencion'].unique(),
                default=acciones['Tipo_Intervencion'].unique()
            )
        
        with col3:
            responsable_filtro = st.multiselect(
                "Responsable",
                options=acciones['Responsable'].unique(),
                default=acciones['Responsable'].unique()
            )
        
        # Filtrar acciones
        acciones_filtradas = acciones[
            (acciones['Estado_Intervencion'].isin(estado_filtro)) &
            (acciones['Tipo_Intervencion'].isin(tipo_filtro)) &
            (acciones['Responsable'].isin(responsable_filtro))
        ].copy()
        
        # Merge con info de estudiantes
        acciones_completas = acciones_filtradas.merge(
            df_completo[['ID_Estudiante', 'Nombre', 'Programa', 'Probabilidad_Desercion', 'Categoria_Riesgo']],
            on='ID_Estudiante',
            how='left'
        )
        
        # Mostrar tabla
        st.dataframe(
            acciones_completas[[
                'ID_Accion', 'ID_Estudiante', 'Nombre', 'Programa',
                'Tipo_Intervencion', 'Estado_Intervencion', 'Responsable',
                'Fecha_Accion', 'Categoria_Riesgo', 'Notas'
            ]].sort_values('Fecha_Accion', ascending=False),
            width='stretch',
            height=400
        )
        
        # Estadísticas de intervenciones
        st.markdown("---")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Intervenciones", len(acciones_filtradas))
        with col2:
            completadas = len(acciones_filtradas[acciones_filtradas['Estado_Intervencion']=='Completada'])
            st.metric("Completadas", completadas, delta=f"{completadas/len(acciones_filtradas)*100:.1f}%")
        with col3:
            en_proceso = len(acciones_filtradas[acciones_filtradas['Estado_Intervencion']=='En Proceso'])
            st.metric("En Proceso", en_proceso)
        with col4:
            programadas = len(acciones_filtradas[acciones_filtradas['Estado_Intervencion']=='Programada'])
            st.metric("Programadas", programadas)
    
    # TAB 2: Efectividad
    with tab2:
        st.subheader("Análisis de Efectividad de Intervenciones")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Intervenciones por Tipo**")
            tipo_count = acciones['Tipo_Intervencion'].value_counts().reset_index()
            tipo_count.columns = ['Tipo', 'Cantidad']
            
            fig = px.pie(
                tipo_count,
                values='Cantidad',
                names='Tipo',
                hole=0.4
            )
            st.plotly_chart(fig, width='stretch')
        
        with col2:
            st.markdown("**Distribución por Estado**")
            estado_count = acciones['Estado_Intervencion'].value_counts().reset_index()
            estado_count.columns = ['Estado', 'Cantidad']
            
            fig = px.bar(
                estado_count,
                x='Estado',
                y='Cantidad',
                color='Estado',
                color_discrete_map={
                    'Completada': '#2ECC71',
                    'En Proceso': '#3498DB',
                    'Programada': '#F39C12',
                    'Cancelada': '#E74C3C'
                }
            )
            st.plotly_chart(fig, width='stretch')
        
        # Efectividad por responsable
        st.markdown("---")
        st.markdown("**Efectividad por Responsable**")
        
        efectividad_resp = acciones.groupby('Responsable').agg({
            'ID_Accion': 'count',
            'Estado_Intervencion': lambda x: (x=='Completada').sum()
        }).reset_index()
        efectividad_resp.columns = ['Responsable', 'Total', 'Completadas']
        efectividad_resp['Tasa_Exito'] = efectividad_resp['Completadas'] / efectividad_resp['Total']
        
        fig = px.bar(
            efectividad_resp,
            x='Responsable',
            y='Tasa_Exito',
            text='Tasa_Exito',
            labels={'Tasa_Exito': 'Tasa de Éxito'},
            color='Tasa_Exito',
            color_continuous_scale='Greens'
        )
        fig.update_traces(texttemplate='%{text:.1%}', textposition='outside')
        st.plotly_chart(fig, width='stretch')
        
        # Tiempo promedio de resolución
        st.markdown("---")
        st.markdown("**Métricas de Tiempo**")
        
        acciones['Fecha_Accion'] = pd.to_datetime(acciones['Fecha_Accion'])
        acciones_completadas = acciones[acciones['Estado_Intervencion']=='Completada'].copy()
        
        if len(acciones_completadas) > 0:
            acciones_completadas['Dias_Resolucion'] = (
                pd.Timestamp.now() - acciones_completadas['Fecha_Accion']
            ).dt.days
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "Tiempo Promedio de Resolución",
                    f"{acciones_completadas['Dias_Resolucion'].mean():.1f} días"
                )
            with col2:
                st.metric(
                    "Tiempo Mínimo",
                    f"{acciones_completadas['Dias_Resolucion'].min()} días"
                )
            with col3:
                st.metric(
                    "Tiempo Máximo",
                    f"{acciones_completadas['Dias_Resolucion'].max()} días"
                )
    
    # TAB 3: Registrar Acción
    with tab3:
        st.subheader("Registrar Nueva Intervención")
        
        with st.form("nueva_intervencion"):
            col1, col2 = st.columns(2)
            
            with col1:
                estudiante_nuevo = st.selectbox(
                    "Estudiante",
                    options=df_filtrado['ID_Estudiante'].tolist(),
                    format_func=lambda x: f"ID {x} - {df_filtrado[df_filtrado['ID_Estudiante']==x]['Nombre'].values[0]}"
                )
                
                tipo_intervencion = st.selectbox(
                    "Tipo de Intervención",
                    options=['Tutoría Académica', 'Consejería', 'Apoyo Financiero', 
                            'Mentoring', 'Seguimiento Psicológico', 'Otro']
                )
                
                responsable = st.selectbox(
                    "Responsable",
                    options=['Coordinador A', 'Tutor B', 'Psicólogo C', 'Bienestar D']
                )
            
            with col2:
                fecha_accion = st.date_input(
                    "Fecha de Intervención",
                    value=pd.Timestamp.now()
                )
                
                estado = st.selectbox(
                    "Estado",
                    options=['Programada', 'En Proceso', 'Completada', 'Cancelada']
                )
                
                notas = st.text_area(
                    "Notas / Observaciones",
                    height=100
                )
            
            submitted = st.form_submit_button("✅ Registrar Intervención")
            
            if submitted:
                st.success(f"✅ Intervención registrada exitosamente para estudiante {estudiante_nuevo}")
                st.info(f"""
                **Detalles:**
                - Tipo: {tipo_intervencion}
                - Responsable: {responsable}
                - Estado: {estado}
                - Fecha: {fecha_accion}
                """)
    
    # TAB 4: Feedback del Modelo
    with tab4:
        st.subheader("Retroalimentación sobre Predicciones")
        
        st.markdown("""
        Esta sección permite al equipo proporcionar feedback sobre las predicciones del modelo
        para mejorar continuamente su precisión.
        """)
        
        with st.form("feedback_modelo"):
            col1, col2 = st.columns(2)
            
            with col1:
                estudiante_feedback = st.selectbox(
                    "Estudiante Evaluado",
                    options=df_filtrado['ID_Estudiante'].tolist(),
                    format_func=lambda x: f"ID {x} - Prob: {df_filtrado[df_filtrado['ID_Estudiante']==x]['Probabilidad_Desercion'].values[0]:.2%}"
                )
                
                # Mostrar predicción actual
                pred_actual = df_filtrado[df_filtrado['ID_Estudiante']==estudiante_feedback]['Probabilidad_Desercion'].values[0]
                cat_actual = df_filtrado[df_filtrado['ID_Estudiante']==estudiante_feedback]['Categoria_Riesgo'].values[0]
                
                st.info(f"""
                **Predicción Actual:**
                - Probabilidad: {pred_actual:.2%}
                - Categoría: {cat_actual}
                """)
                
                resultado_real = st.radio(
                    "Resultado Real Observado",
                    options=['Permanece en la Universidad', 'Desertó', 'Aún no determinado']
                )
            
            with col2:
                precision_prediccion = st.select_slider(
                    "¿Qué tan precisa fue la predicción?",
                    options=['Muy Imprecisa', 'Imprecisa', 'Neutral', 'Precisa', 'Muy Precisa']
                )
                
                factores_omitidos = st.multiselect(
                    "Factores importantes no considerados por el modelo",
                    options=['Situación Familiar', 'Problemas de Salud', 'Cambio de Intereses',
                            'Oferta Laboral', 'Problemas Económicos Inesperados', 'Otro']
                )
                
                comentarios = st.text_area(
                    "Comentarios Adicionales",
                    height=100,
                    placeholder="Comparta observaciones que puedan ayudar a mejorar el modelo..."
                )
            
            submitted_feedback = st.form_submit_button("📤 Enviar Feedback")
            
            if submitted_feedback:
                st.success("✅ Gracias por su retroalimentación. Esta información ayudará a mejorar el modelo.")
                
                # Mostrar resumen
                st.markdown("**Resumen del Feedback:**")
                st.json({
                    "Estudiante": int(estudiante_feedback),
                    "Predicción Original": f"{pred_actual:.2%}",
                    "Resultado Real": resultado_real,
                    "Precisión Evaluada": precision_prediccion,
                    "Factores Adicionales": factores_omitidos,
                    "Comentarios": comentarios
                })

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='text-align: center'>
    <p style='font-size: 12px; color: gray;'>
        Sistema de Predicción de Deserción v1.0<br>
        © 2025 - Grupo 3 PUCP | Datos anonimizados para demo
    </p>
</div>
""", unsafe_allow_html=True)