import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Визуализация векторных полей", layout="wide")
st.title("Научная визуализация векторных полей")
st.markdown("Интерактивное приложение для визуализации двумерных векторных полей")

st.sidebar.header("Параметры визуализации")

field_type = st.sidebar.selectbox(
    "Тип векторного поля",
    ["Источник (сток)", "Вихрь", "Вихреисточник", "Диполь", "Равномерный поток", "Седло (критическая точка)", "Суперпозиция: поток + источник + сток"]
)

grid_size = st.sidebar.slider("Размер сетки для стрелок (N x N)", 10, 50, 25)
show_grid = st.sidebar.checkbox("Показать сетку", True)
show_streamlines = st.sidebar.checkbox("Показать линии тока", True)

# Масштаб стрелок для разных полей
if field_type == "Диполь":
    st.sidebar.markdown(" *Для диполя: уменьшите масштаб (5-15), чтобы стрелки стали длиннее*")
    arrow_scale = st.sidebar.slider("Масштаб стрелок (чем меньше, тем длиннее)", 2, 30, 10, 1)
elif field_type.startswith("Суперпозиция"):
    arrow_scale = st.sidebar.slider("Масштаб стрелок (чем меньше, тем длиннее)", 2, 40, 7, 1)
elif field_type.startswith("Седло"):
    arrow_scale = st.sidebar.slider("Масштаб стрелок (чем меньше, тем длиннее)", 2, 40, 8, 1)
else:
    arrow_scale = st.sidebar.slider("Множитель длины стрелок", 0.1, 2.0, 0.5, 0.05)

# Динамические параметры
Q = 1.0
Gamma = 1.0
M = 1.0

if field_type in ["Источник (сток)", "Вихреисточник"]:
    Q = st.sidebar.slider("Мощность источника Q (+ источник, - сток)", -2.0, 2.0, 1.0, 0.1)

if field_type in ["Вихрь", "Вихреисточник"]:
    Gamma = st.sidebar.slider("Циркуляция Γ", -2.0, 2.0, 1.0, 0.1)

if field_type == "Диполь":
    M = st.sidebar.slider("Момент диполя M", 0.5, 5.0, 1.0, 0.1)

if field_type == "Равномерный поток":
    flow_angle = st.sidebar.slider("Угол равномерного потока (градусы)", 0, 360, 0)
else:
    flow_angle = 0

# Параметр седла: u = k*x, v = -k*y
k = 1.0
if field_type.startswith("Седло"):
    k = st.sidebar.slider("Коэффициент деформации k", 0.2, 3.0, 1.0, 0.1)

# Параметры суперпозиции: равномерный поток вдоль оси x + источник в (-a, 0) + сток в (a, 0)
V0 = 0.5
a = 1.0
if field_type.startswith("Суперпозиция"):
    Q = st.sidebar.slider("Мощность источника и стока Q", 0.5, 10.0, 3.0, 0.1)
    V0 = st.sidebar.slider("Скорость равномерного потока V₀", 0.1, 2.0, 0.5, 0.1)
    a = st.sidebar.slider("Расстояние от начала координат до источника и стока a", 0.3, 2.0, 1.0, 0.1)

eps = 1e-6

# Координатная сетка для стрелок (quiver)
x = np.linspace(-3, 3, grid_size)
y = np.linspace(-3, 3, grid_size)
X, Y = np.meshgrid(x, y)

# Более мелкая сетка для линий тока (streamplot)
x_stream = np.linspace(-3, 3, 100)
y_stream = np.linspace(-3, 3, 100)
Xs, Ys = np.meshgrid(x_stream, y_stream)

# Расчёт полей
if field_type == "Вихрь":
    r2 = X**2 + Y**2 + eps
    U = -Gamma * Y / (2*np.pi * r2)
    V = Gamma * X / (2*np.pi * r2)
    title = f"Вихрь (Γ = {Gamma})"
    r2s = Xs**2 + Ys**2 + eps
    Us = -Gamma * Ys / (2*np.pi * r2s)
    Vs = Gamma * Xs / (2*np.pi * r2s)

elif field_type == "Источник (сток)":
    r2 = X**2 + Y**2 + eps
    U = Q * X / (2*np.pi * r2)
    V = Q * Y / (2*np.pi * r2)
    type_name = "Источник" if Q > 0 else "Сток"
    title = f"{type_name} (Q = {Q})"
    r2s = Xs**2 + Ys**2 + eps
    Us = Q * Xs / (2*np.pi * r2s)
    Vs = Q * Ys / (2*np.pi * r2s)

elif field_type == "Вихреисточник":
    r2 = X**2 + Y**2 + eps
    U = (Q * X - Gamma * Y) / (2*np.pi * r2)
    V = (Q * Y + Gamma * X) / (2*np.pi * r2)
    title = f"Вихреисточник (Q = {Q}, Γ = {Gamma})"
    r2s = Xs**2 + Ys**2 + eps
    Us = (Q * Xs - Gamma * Ys) / (2*np.pi * r2s)
    Vs = (Q * Ys + Gamma * Xs) / (2*np.pi * r2s)

elif field_type == "Диполь":
    r2 = X**2 + Y**2 + eps
    r4 = r2**2
    U = M * (Y**2 - X**2) / (2*np.pi * r4)
    V = M * (-2 * X * Y) / (2*np.pi * r4)
    title = f"Диполь (M = {M})"
    r2s = Xs**2 + Ys**2 + eps
    r4s = r2s**2
    Us = M * (Ys**2 - Xs**2) / (2*np.pi * r4s)
    Vs = M * (-2 * Xs * Ys) / (2*np.pi * r4s)

elif field_type.startswith("Седло"):
    # u = k*x, v = -k*y: в начале координат поле равно нулю (критическая точка), особенности нет
    U = k * X
    V = -k * Y
    title = f"Седло (k = {k}): u = kx, v = −ky"
    Us = k * Xs
    Vs = -k * Ys

elif field_type.startswith("Суперпозиция"):
    # источник в (-a, 0), сток в (a, 0), равномерный поток V0 вдоль оси x
    r1 = (X + a)**2 + Y**2 + eps
    r2 = (X - a)**2 + Y**2 + eps
    U = V0 + Q / (2*np.pi) * ((X + a) / r1 - (X - a) / r2)
    V = Q / (2*np.pi) * (Y / r1 - Y / r2)
    title = f"Суперпозиция: поток + источник + сток (Q = {Q}, V₀ = {V0}, a = {a})"
    r1s = (Xs + a)**2 + Ys**2 + eps
    r2s = (Xs - a)**2 + Ys**2 + eps
    Us = V0 + Q / (2*np.pi) * ((Xs + a) / r1s - (Xs - a) / r2s)
    Vs = Q / (2*np.pi) * (Ys / r1s - Ys / r2s)

else:  # Равномерный поток
    alpha_rad = np.radians(flow_angle)
    U = np.cos(alpha_rad) * np.ones_like(X)
    V = np.sin(alpha_rad) * np.ones_like(Y)
    title = f"Равномерный поток (угол = {flow_angle}°), V₀ = 1"
    Us = np.cos(alpha_rad) * np.ones_like(Xs)
    Vs = np.sin(alpha_rad) * np.ones_like(Ys)

magnitude = np.sqrt(U**2 + V**2)

# ========== ФИГУРА ДЛЯ ОТОБРАЖЕНИЯ В STREAMLIT (нормальный размер) ==========
fig_display, ax_display = plt.subplots(figsize=(10, 8))

q_display = ax_display.quiver(X, Y, U, V, magnitude,
                              scale=arrow_scale,
                              scale_units='xy',
                              cmap='viridis',
                              alpha=0.8,
                              width=0.005)

plt.colorbar(q_display, ax=ax_display, label='Модуль скорости')

if show_streamlines:
    ax_display.streamplot(Xs, Ys, Us, Vs,
                          color='red',
                          linewidth=0.8,
                          density=1.5,
                          arrowsize=0.8)

ax_display.set_title(title, fontsize=14)
ax_display.set_xlabel("x")
ax_display.set_ylabel("y")
if show_grid:
    ax_display.grid(True, linestyle='--', alpha=0.5)
ax_display.axis("equal")
ax_display.set_xlim(-3, 3)
ax_display.set_ylim(-3, 3)

# Отображаем в Streamlit
st.pyplot(fig_display)

# ========== ФУНКЦИЯ ДЛЯ СОХРАНЕНИЯ ВЫСОКОГО РАЗРЕШЕНИЯ (1920×1080, 300 dpi) ==========
def save_high_res():
    fig_save, ax_save = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    
    q_save = ax_save.quiver(X, Y, U, V, magnitude,
                            scale=arrow_scale,
                            scale_units='xy',
                            cmap='viridis',
                            alpha=0.8,
                            width=0.005)
    
    plt.colorbar(q_save, ax=ax_save, label='Модуль скорости')
    
    if show_streamlines:
        ax_save.streamplot(Xs, Ys, Us, Vs,
                           color='red',
                           linewidth=0.8,
                           density=1.5,
                           arrowsize=0.8)
    
    ax_save.set_title(title, fontsize=14)
    ax_save.set_xlabel("x")
    ax_save.set_ylabel("y")
    if show_grid:
        ax_save.grid(True, linestyle='--', alpha=0.5)
    ax_save.axis("equal")
    ax_save.set_xlim(-3, 3)
    ax_save.set_ylim(-3, 3)
    
    fig_save.savefig("vector_field.png", dpi=300, bbox_inches='tight')
    plt.close(fig_save)
    st.success("Изображение сохранено как vector_field.png (1920×1080, 300 dpi)")

if st.button(" Сохранить изображение как PNG (1920×1080, 300 dpi)"):
    save_high_res()

# ========== ИНФОРМАЦИОННЫЕ БЛОКИ ==========
with st.expander(" О текущем течении"):
    if field_type == "Источник (сток)":
        name = "Источник" if Q > 0 else "Сток"
        st.markdown(f"""
        **{name} (Q = {Q})**
        
        **Потенциал скорости и функция тока:**
        $$\\varphi(x,y)=\\frac{{Q}}{{2\\pi}}\\ln\\sqrt{{x^{2}+y^{2}}},\\quad \\psi(x,y)=\\frac{{Q}}{{2\\pi}}\\operatorname{{arctg}}\\frac{{y}}{{x}}$$
        
        **Компоненты скорости:**
        $$u_x = \\frac{{Q}}{{2\\pi}}\\frac{{x}}{{x^{2}+y^{2}}},\\quad u_y = \\frac{{Q}}{{2\\pi}}\\frac{{y}}{{x^{2}+y^{2}}}$$
        
        **Анализ.** Параметр $Q$ определяет мощность течения. При $Q>0$ линии тока расходятся от центра — это источник; при $Q<0$ линии тока сходятся к центру — это сток. Модуль скорости $|\\vec{{v}}| = |Q|/(2\\pi r)$ убывает как $1/r$. Линии тока — радиальные лучи.
        """)
    
    elif field_type == "Вихрь":
        st.markdown(f"""
        **Вихрь (Γ = {Gamma})**
        
        **Потенциал скорости и функция тока:**
        $$\\varphi(x,y)=\\frac{{\\Gamma}}{{2\\pi}}\\operatorname{{arctg}}\\frac{{y}}{{x}},\\quad \\psi(x,y)=-\\frac{{\\Gamma}}{{2\\pi}}\\ln\\sqrt{{x^{2}+y^{2}}}$$
        
        **Компоненты скорости:**
        $$u_x = -\\frac{{\\Gamma}}{{2\\pi}}\\frac{{y}}{{x^{2}+y^{2}}},\\quad u_y = \\frac{{\\Gamma}}{{2\\pi}}\\frac{{x}}{{x^{2}+y^{2}}}$$
        
        **Анализ.** Параметр $\\Gamma$ — циркуляция. При $\\Gamma>0$ вращение против часовой стрелки. Модуль скорости $|\\vec{{v}}| = |\\Gamma|/(2\\pi r)$ убывает как $1/r$. Линии тока — концентрические окружности.
        """)
    
    elif field_type == "Вихреисточник":
        st.markdown(f"""
        **Вихреисточник (Q = {Q}, Γ = {Gamma})**
        
        **Потенциал скорости и функция тока:**
        $$\\varphi(x,y)=\\frac{{Q}}{{2\\pi}}\\ln r + \\frac{{\\Gamma}}{{2\\pi}}\\theta,\\quad \\psi(x,y)=\\frac{{Q}}{{2\\pi}}\\theta - \\frac{{\\Gamma}}{{2\\pi}}\\ln r$$
        
        где $r = \\sqrt{{x^{2}+y^{2}}}$, $\\theta = \\operatorname{{arctg}}\\dfrac{{y}}{{x}}$.
        
        **Компоненты скорости:**
        $$u_x = \\frac{{Qx - \\Gamma y}}{{2\\pi(x^{2}+y^{2})}},\\quad u_y = \\frac{{Qy + \\Gamma x}}{{2\\pi(x^{2}+y^{2})}}$$
        
        **Анализ.** Вихреисточник — суперпозиция источника и вихря. Линии тока — логарифмические спирали. При $Q=0$ — вихрь, при $\\Gamma=0$ — источник.
        """)
    
    elif field_type == "Диполь":
        st.markdown(f"""
        **Диполь (ориентация по оси X, M = {M})**
        
        **Потенциал скорости и функция тока:**
        $$\\varphi(x,y)=\\frac{{M}}{{2\\pi}}\\frac{{x}}{{x^{2}+y^{2}}},\\quad \\psi(x,y)=-\\frac{{M}}{{2\\pi}}\\frac{{y}}{{x^{2}+y^{2}}}$$
        
        **Компоненты скорости:**
        $$u_x = \\frac{{M}}{{2\\pi}}\\frac{{y^{2} - x^{2}}}{{(x^{2}+y^{2})^{2}}},\\quad u_y = -\\frac{{M}}{{2\\pi}}\\frac{{2xy}}{{(x^{2}+y^{2})^{2}}}$$
        
        **Анализ.** Диполь возникает при сближении источника и стока равной интенсивности. Момент диполя $M$ задаётся пользователем. Модуль скорости $|\\vec{{v}}| \\sim M/r^{3}$. Линии тока — окружности, проходящие через начало координат, с центрами на оси $y$.
        """)
    
    elif field_type.startswith("Седло"):
        st.markdown(f"""
        **Седло (k = {k})**
        
        **Потенциал скорости и функция тока:**
        $$\\varphi(x,y)=\\frac{{k}}{{2}}\\left(x^{2}-y^{2}\\right),\\quad \\psi(x,y)=k\\,xy$$
        
        **Компоненты скорости:**
        $$u_x = kx,\\quad u_y = -ky$$
        
        **Анализ.** Течение вблизи критической точки (точки торможения): в начале координат скорость равна нулю, направление поля там не определено. Линии тока — гиперболы $xy=\\mathrm{{const}}$, оси координат — линии тока, разделяющие области течения. Модуль скорости $|\\vec{{v}}| = k r$ растёт линейно, особенностей поле не имеет.
        """)

    elif field_type.startswith("Суперпозиция"):
        st.markdown(f"""
        **Суперпозиция: равномерный поток, источник и сток (Q = {Q}, V₀ = {V0}, a = {a})**
        
        **Компоненты скорости** (источник в $(-a,0)$, сток в $(a,0)$):
        $$u_x = V_0 + \\frac{{Q}}{{2\\pi}}\\left[\\frac{{x+a}}{{(x+a)^{2}+y^{2}}} - \\frac{{x-a}}{{(x-a)^{2}+y^{2}}}\\right],\\quad u_y = \\frac{{Q}}{{2\\pi}}\\left[\\frac{{y}}{{(x+a)^{2}+y^{2}}} - \\frac{{y}}{{(x-a)^{2}+y^{2}}}\\right]$$
        
        **Анализ.** Поля складываются, так как течение потенциальное. Линии тока выходят из источника, входят в сток и обтекают их; часть линий замыкается между источником и стоком. Чем больше $Q$ и $a$ и чем меньше $V_0$, тем больше область замкнутых линий тока.
        """)

    else:  # Равномерный поток
        st.markdown(f"""
        **Равномерный поток (угол = {flow_angle}°)**
        
        **Потенциал скорости и функция тока:**
        $$\\varphi(x,y)= V_0(x\\cos\\alpha_0 + y\\sin\\alpha_0),\\quad \\psi(x,y)= V_0(y\\cos\\alpha_0 - x\\sin\\alpha_0)$$
        
        **Компоненты скорости:**
        $$u_x = V_0\\cos\\alpha_0,\\quad u_y = V_0\\sin\\alpha_0$$
        
        **Анализ.** При $\\alpha_0 = 0$ поток направлен вдоль оси $x$; при $\\alpha_0 = 90^\\circ$ — вдоль оси $y$. Линии тока — параллельные прямые.
        """)

with st.expander(" О приложении"):
    st.markdown(r"""
    **Реализованные типы полей:**
    - **Источник (сток)** – радиальное течение
    - **Вихрь** – круговое течение  
    - **Вихреисточник** – спирали
    - **Диполь** – замкнутые линии тока
    - **Равномерный поток** – параллельные линии
    - **Седло** – критическая точка, гиперболические линии тока
    - **Суперпозиция** – поток + источник + сток
    
    **Технологии:** Python, NumPy, Matplotlib, Streamlit.
    
    **Особенности реализации:**
    - Для стрелок (`quiver`) используется сетка до 50×50 точек (читаемость)
    - Для линий тока (`streamplot`) — сетка 100×100 точек (плавность)
    - Добавлена константа ε = 10⁻⁶ для избежания деления на ноль в особых точках
    """)
