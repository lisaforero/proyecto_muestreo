# app.py
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# Configuración de página
st.set_page_config(page_title="Estudio de Reducción de Colesterol LDL", layout="wide")

# Cargar dataset
df = pd.read_csv("datos_estudio_colesterol_ancova.csv")

# Crear nueva columna de reducción
df['Reduccion_LDL'] = df['LDL_Inicial'] - df['LDL_Final']

# ================== Secciones ==================
st.sidebar.title("MUESTREO")
st.title("Estudio de Reducción de Colesterol LDL según tipo de dieta")
secciones = ["Contexto y Datos", "EDA y Estadísticas", "ANOVA y Post-hoc", "Modelo Lineal", "Recomendaciones"]
seccion = st.sidebar.radio("Selecciona la sección del análisis", secciones)

# ================== Sección 1: Contexto y Datos ==================
if seccion == "Contexto y Datos":
    st.header("Contexto del estudio")
    st.markdown("""
    El colesterol LDL, conocido como *colesterol malo*, es una lipoproteína que transporta colesterol desde el hígado hacia los tejidos del cuerpo.  
    Cuando hay niveles elevados de LDL en sangre, este puede acumularse en las paredes de las arterias formando placas, lo que incrementa el riesgo de **aterosclerosis**, infartos y otras enfermedades cardiovasculares.

    Reducir el colesterol LDL es un objetivo clave en la prevención de enfermedades cardíacas. Para ello, se pueden emplear diferentes estrategias, entre ellas:

    - **Modificaciones dietéticas:** las dietas bajas en grasas saturadas y ricas en fibra pueden disminuir los niveles de LDL. Ejemplos incluyen la dieta Mediterránea o dietas intensivas específicas.  
    - **Tratamientos farmacológicos:** como los medicamentos hipolipemiantes que ayudan a reducir la síntesis de colesterol en el hígado.

    En este estudio se comparan tres tipos de dieta en un grupo de 30 pacientes para evaluar su efecto sobre la reducción del LDL:

    - **Dieta A (Control):** dieta estándar sin intervenciones especiales.  
    - **Dieta B (Mediterránea):** rica en frutas, verduras, aceite de oliva y pescado, conocida por sus efectos cardioprotectores.  
    - **Dieta C (Intensiva):** intervención dietética más estricta diseñada para maximizar la reducción de LDL.

    El análisis incluye estadística descriptiva, análisis de varianza (ANOVA), pruebas post-hoc y un modelo lineal para determinar diferencias significativas entre los tratamientos.  

    Referencia: [Actualidad Sanitaria](https://actualidadsanitaria.com/vida-saludable/tratamientos-hipolipemiantes-que-son-y-como-funcionan/)
    """)

    st.header("Datos del estudio")
    st.dataframe(df.style.set_properties(**{
    'background-color': '#cce6ff',
    'color': 'black',
    'border-color': 'black'
    }))

# ================== Sección 2: EDA y Estadísticas ==================
elif seccion == "EDA y Estadísticas":
    st.header("Estadísticas descriptivas por tipo de dieta")
    stats = df.groupby('Tratamiento')['Reduccion_LDL'].agg(
        Promedio='mean',
        Mediana='median',
        Desviacion='std',
        Minimo='min',
        Maximo='max',
        Q1=lambda x: np.percentile(x, 25),
        Q3=lambda x: np.percentile(x, 75)
    ).reset_index()
    
    st.dataframe(stats.style.set_properties(**{
        'background-color': '#cce6ff',
        'color': 'black',
        'border-color': 'black'
    }))
    
    st.markdown("Se observa que la dieta intensiva (C) tiende a tener una mayor reducción promedio de LDL en comparación con las otras dietas, lo que sugiere un efecto más marcado del tratamiento. Las desviaciones estándar muestran la variabilidad entre pacientes.")

    st.header("Diagrama de dispersión")
    fig = px.scatter(df, x='LDL_Inicial', y='LDL_Final', color='Tratamiento',
                     labels={'LDL_Inicial':'LDL Inicial', 'LDL_Final':'LDL Final'},
                     title="Relación entre LDL Inicial y Final por Tratamiento",
                     hover_data=['Paciente_ID'])
    st.plotly_chart(fig)
    st.markdown("Se puede observar cómo cada dieta impacta en la reducción del LDL. La dieta intensiva (C) tiende a concentrar más puntos en reducciones altas.")

    st.header("Boxplot de Reducción de LDL por Dieta")
    fig2 = px.box(df, x='Tratamiento', y='Reduccion_LDL', color='Tratamiento',
                  labels={'Reduccion_LDL':'Reducción de LDL', 'Tratamiento':'Tipo de Dieta'},
                  title="Distribución de la reducción de LDL por dieta")
    st.plotly_chart(fig2)
    st.markdown("El boxplot permite visualizar la mediana, rango intercuartílico y posibles valores atípicos de la reducción de LDL para cada dieta. Se aprecia que la dieta intensiva (C) tiene la mediana más alta y menor dispersión relativa que el resto.")

# ================== Sección 3: ANOVA y Post-hoc ==================
elif seccion == "ANOVA y Post-hoc":
    st.header("ANOVA de un factor: Reducción de LDL según Dieta")
    model = smf.ols('Reduccion_LDL ~ C(Tratamiento)', data=df).fit()

    # ANOVA
    anova_table = sm.stats.anova_lm(model, typ=2).reset_index()
    anova_table.rename(columns={'index':'Fuente', 'sum_sq':'Suma Cuadrados', 'df':'Grados Libertad', 'F':'F', 'PR(>F)':'p-valor'}, inplace=True)
    st.dataframe(anova_table.style.set_properties(**{
    'background-color': '#cce6ff',
    'color': 'black',
    'border-color': 'black'
    }))
    st.markdown("Un valor p menor a 0.05 indica que al menos un tratamiento tiene un efecto significativamente diferente en la reducción de LDL.")

    # Post-hoc Tukey
    st.header("Post-hoc Tukey HSD")
    tukey = pairwise_tukeyhsd(endog=df['Reduccion_LDL'], groups=df['Tratamiento'], alpha=0.05)
    tukey_df = pd.DataFrame(data=tukey._results_table.data[1:], columns=tukey._results_table.data[0])
    tukey_df.rename(columns={
        'group1':'Tratamiento1',
        'group2':'Tratamiento2',
        'meandiff':'Diferencia Medias',
        'p-adj':'p_valor_ajustado',
        'lower':'LI 95%',
        'upper':'LS 95%',
        'reject':'Diferencia Significativa'
    }, inplace=True)
    st.dataframe(tukey_df.style.set_properties(**{
    'background-color': '#cce6ff',
    'color': 'black',
    'border-color': 'black'
    }))
    st.markdown("Se puede identificar qué pares de dietas difieren significativamente. Por ejemplo, si `Diferencia_Significativa=True`, la reducción de LDL entre esas dietas es estadísticamente significativa.")

# ================== Sección 4: Modelo Lineal ==================
elif seccion == "Modelo Lineal":
    st.header("Modelo Lineal OLS")
    model = smf.ols('Reduccion_LDL ~ C(Tratamiento)', data=df).fit()
    summary_df = pd.DataFrame({
        'Coeficiente': ['Dieta Control (Intercepto)', 'Dieta Mediterránea vs Control', 'Dieta Intensiva vs Control'],
        'Valor': model.params.values,
        'Error Estándar': model.bse.values,
        't': model.tvalues.values,
        'p-valor': model.pvalues.values
    })
    st.dataframe(summary_df.style.set_properties(**{
    'background-color': '#cce6ff',
    'color': 'black',
    'border-color': 'black'
    }))
    
    st.markdown(""" 
    - El intercepto representa la reducción promedio de LDL para la dieta control (A).  
    - Los coeficientes comparativos muestran cuánto más se reduce el LDL en promedio con la dieta Mediterránea (B) o Intensiva (C) en comparación con la dieta control.  
    - Valores de p < 0.05 indican diferencias significativas respecto al control.
    """)

# ================== Sección 5: Recomendaciones ==================
elif seccion == "Recomendaciones":
    st.header("Recomendaciones y conclusiones")
    st.markdown("""
    1. La dieta intensiva (C) mostró la mayor reducción promedio de LDL, seguida de la dieta Mediterránea (B) y finalmente la dieta control (A).  
    2. Dado que el dataset es pequeño (30 pacientes), los resultados deben interpretarse con cautela; el tamaño reducido implica que la variabilidad puede afectar la significancia estadística.  
    3. Para estudios futuros se recomienda aumentar el tamaño de muestra y controlar posibles variables confusoras.  
    4. El modelo OLS confirma diferencias significativas en la reducción de LDL según el tipo de dieta.  
    5. Las gráficas de dispersión permiten visualizar claramente la efectividad de cada dieta.
    """)
