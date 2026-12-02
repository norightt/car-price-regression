from pathlib import Path
import pickle
import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
from preprocess import RAW_COLUMNS

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Car price prediction', layout='wide')
st.title('Прогноз стоимости автомобиля')
if not (ROOT / 'model.pickle').exists():
    st.error('Сначала выполните ноутбук до конца, чтобы создать model.pickle и eda.csv.')
    st.stop()
@st.cache_resource
def load_model():
    with open(ROOT / 'model.pickle', 'rb') as f:
        return pickle.load(f)
bundle = load_model()
model = bundle['model']
t1, t2, t3 = st.tabs(['Прогноз','EDA','Коэффициенты'])
with t1:
    st.write('Загрузите CSV с исходными характеристиками (единицы измерения как в обучающих данных).')
    st.caption(', '.join(RAW_COLUMNS))
    example = pd.DataFrame([dict(name='Maruti Swift', year=2015, km_driven=60000, fuel='Petrol', seller_type='Individual', transmission='Manual', owner='First Owner', mileage='18 kmpl', engine='1197 CC', max_power='82 bhp', torque='115Nm@ 4000rpm', seats=5)])
    st.download_button('Скачать пример CSV', example.to_csv(index=False), 'example.csv', 'text/csv')
    file = st.file_uploader('CSV-файл', type='csv')
    if file is not None:
        try:
            data = pd.read_csv(file)
            missing = sorted(set(RAW_COLUMNS) - set(data.columns))
            if missing:
                st.error('Не хватает столбцов: ' + ', '.join(missing))
            elif data.empty:
                st.warning('Файл не содержит строк.')
            else:
                result = data.copy()
                result['predicted_price'] = model.predict(data[RAW_COLUMNS])
                st.dataframe(result)
                if (result['predicted_price'] < 0).any():
                    st.warning('Линейная модель иногда выдаёт отрицательные прогнозы.')
                st.download_button('Скачать прогнозы', result.to_csv(index=False), 'predictions.csv', 'text/csv')
        except Exception as e:
            st.error(f'Не удалось обработать файл: {e}')
with t2:
    eda = pd.read_csv(ROOT / 'eda.csv')
    col = st.selectbox('Числовой признак', eda.columns)
    fig, ax = plt.subplots()
    ax.hist(eda[col].dropna(), bins=35)
    ax.set(xlabel=col, ylabel='Количество')
    st.pyplot(fig); plt.close(fig)
    col2 = st.selectbox('Связь с ценой', [c for c in eda if c != 'selling_price'])
    fig, ax = plt.subplots()
    ax.scatter(eda[col2], eda['selling_price'], alpha=.25, s=8)
    ax.set(xlabel=col2, ylabel='selling_price')
    st.pyplot(fig); plt.close(fig)
with t3:
    st.subheader('Корреляционная матрица')

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.heatmap(
        eda.corr(numeric_only=True),
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)
    weights = pd.Series(bundle['coefficients'], index=bundle['feature_names'])
    n = st.slider('Количество признаков', 5, max(5, min(50, len(weights))), min(20, len(weights)))
    selected = weights.loc[weights.abs().nlargest(n).index].sort_values()
    fig, ax = plt.subplots(figsize=(8, max(4, n*.28)))
    selected.plot.barh(ax=ax)
    ax.set_xlabel('Коэффициент регрессии')
    st.pyplot(fig); plt.close(fig)
    st.caption('Числовые признаки стандартизованы, OHE-признаки бинарны. Коэффициенты показывают условные ассоциации, а не причинный эффект.')
