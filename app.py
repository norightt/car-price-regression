        except Exception as e:
            st.error(f'Не удалось обработать файл: {e}')
elif section == 'EDA':
    import matplotlib.pyplot as plt
    import seaborn as sns

    eda = load_eda()
    col = st.selectbox('Числовой признак', eda.columns)
    fig, ax = plt.subplots()
    ax.hist(eda[col].dropna(), bins=35)
    ax.set(xlabel=col, ylabel='Количество')
    st.pyplot(fig)
    plt.close(fig)
    col2 = st.selectbox('Связь с ценой', [c for c in eda if c != 'selling_price'])
    fig, ax = plt.subplots()
    ax.scatter(eda[col2], eda['selling_price'], alpha=.25, s=8)
    ax.set(xlabel=col2, ylabel='selling_price')
    st.pyplot(fig)
    plt.close(fig)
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
elif section == 'Коэффициенты':
    import matplotlib.pyplot as plt

    try:
        bundle = load_model()
    except Exception as e:
        st.error(f'Не удалось загрузить модель: {e}')
        st.stop()
    weights = pd.Series(bundle['coefficients'], index=bundle['feature_names'])
    n = st.slider('Количество признаков', 5, max(5, min(50, len(weights))), min(20, len(weights)))
    selected = weights.loc[weights.abs().nlargest(n).index].sort_values()
    fig, ax = plt.subplots(figsize=(8, max(4, n*.28)))
    selected.plot.barh(ax=ax)
    ax.set_xlabel('Коэффициент регрессии')
    st.pyplot(fig)
    plt.close(fig)
    st.caption('Числовые признаки стандартизованы, OHE-признаки бинарны. Коэффициенты показывают условные ассоциации, а не причинный эффект.')
