"""
Esquema de Volúmenes Finitos con Upwind para la Ecuación de Advección 1D

Ecuación: ∂u/∂t + a(x,t) ∂u/∂x = 0
Donde:
    - u(x,t) es la variable transportada
    - a puede ser constante o una función de x y t
    - El dominio es [x_min, x_max]
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

class FiniteVolumeUpwind:
    """
    Esquema de Volúmenes Finitos con Upwind para advección 1D
    """
    
    def __init__(self, x_min=0, x_max=1, nx=100, a=1.0, dx=None):
        """
        Inicialización del esquema
        
        Parámetros:
        -----------
        x_min : float
            Límite inferior del dominio
        x_max : float
            Límite superior del dominio
        nx : int
            Número de volúmenes finitos (células)
        a : float or callable
            Velocidad de advección constante o función a(x, t)
        dx : float, optional
            Espaciamiento de malla (calculado automáticamente si no se proporciona)
        """
        self.x_min = x_min
        self.x_max = x_max
        self.nx = nx
        self.a = a
        self.a_func = a if callable(a) else None
        self.a_is_variable = callable(a)
        
        # Calcular espaciamiento de malla
        self.dx = (x_max - x_min) / nx if dx is None else dx
        
        # Crear malla (centros de células)
        self.x = np.linspace(x_min + self.dx/2, x_max - self.dx/2, nx)
        
        # Solución inicial
        self.u = np.zeros(nx)
        self.u_new = np.zeros(nx)
        
        # Tiempo
        self.t = 0.0
        
    def condicion_inicial(self, tipo='gaussiana', x0=0.3, sigma=0.05):
        """
        Establecer la condición inicial
        
        Parámetros:
        -----------
        tipo : str
            'gaussiana' - pulso gaussiano
            'cuadrada' - onda cuadrada
            'senoidal' - onda senoidal
        x0 : float
            Posición del pulso
        sigma : float
            Ancho del pulso (para gaussiana)
        """
        if tipo == 'gaussiana':
            self.u = np.exp(-((self.x - x0)**2) / (2 * sigma**2))
        elif tipo == 'cuadrada':
            self.u = np.where((self.x >= x0 - sigma) & (self.x <= x0 + sigma), 1.0, 0.0)
        elif tipo == 'senoidal':
            self.u = np.sin(2 * np.pi * (self.x - x0) / (2 * sigma))
            self.u = np.where(self.u > 0, self.u, 0)
        else:
            raise ValueError(f"Tipo de condición inicial no reconocido: {tipo}")
    
    def aplicar_condiciones_borde(self, tipo='dirichlet'):
        """
        Aplicar condiciones de borde
        
        Parámetros:
        -----------
        tipo : str
            'periodico' - condiciones periódicas
            'dirichlet' - u = 0 en los bordes
            'neumann' - ∂u/∂x = 0 en los bordes
        """
        if tipo == 'periodico':
            # Para condiciones periódicas, extender el dominio virtualmente
            return
        elif tipo == 'dirichlet':
            self.u[0] = 0.0
            self.u[-1] = 0.0
        elif tipo == 'neumann':
            # Condición de Neumann homogénea
            self.u[0] = self.u[1]
            self.u[-1] = self.u[-2]
    
    def calcular_a_interface(self, t):
        """
        Calcular la velocidad a en los bordes de las células.

        Para una velocidad variable, se evalúa en los puntos de interfaz
        x_{i+1/2} = x_min + i*dx, con i=0,...,nx.
        """
        x_interfaces = np.linspace(self.x_min, self.x_max, self.nx + 1)
        if self.a_is_variable:
            a_int = np.asarray(self.a_func(x_interfaces, t), dtype=float)
        else:
            a_int = np.full(self.nx + 1, float(self.a))
        return a_int

    def paso_tiempo_upwind(self, dt, condicion_borde='dirichlet'):
        """
        Realizar un paso de tiempo con el esquema upwind.

        Usa la forma flux-based:
            u_i^{n+1} = u_i^n - dt/dx (F_{i+1/2} - F_{i-1/2})
        con F_{i+1/2} = a_{i+1/2} u_{upwind}.
        """
        # Calcular velocidad en las interfaces de las células
        a_int = self.calcular_a_interface(self.t)
        courant = np.max(np.abs(a_int)) * dt / self.dx

        if courant > 1.0:
            print(f"Advertencia: Número de Courant {courant:.4f} > 1. Inestabilidad posible.")

        # Condiciones en los valores ficticios para los bordes
        if condicion_borde == 'periodico':
            u_ghost_left = self.u[-1]
            u_ghost_right = self.u[0]
        elif condicion_borde == 'dirichlet':
            u_ghost_left = 0.0
            u_ghost_right = 0.0
        else:  # neumann
            u_ghost_left = self.u[0]
            u_ghost_right = self.u[-1]

        # Flujo en las interfaces
        flux = np.zeros(self.nx + 1)
        flux[0] = a_int[0] * (u_ghost_left if a_int[0] >= 0 else self.u[0])
        flux[-1] = a_int[-1] * (self.u[-1] if a_int[-1] >= 0 else u_ghost_right)

        for i in range(1, self.nx):
            flux[i] = a_int[i] * (self.u[i-1] if a_int[i] >= 0 else self.u[i])

        # Actualizar solución con el esquema basado en flujo
        self.u_new[:] = self.u - (dt / self.dx) * (flux[1:] - flux[:-1])
        self.u[:] = self.u_new[:]
        self.t += dt

        return dt
    
    def integrar(self, t_final, dt, condicion_borde='dirichlet', num_snapshots=10):
        """
        Integrar desde t=0 hasta t=t_final
        
        Parámetros:
        -----------
        t_final : float
            Tiempo final
        dt : float
            Paso de tiempo
        condicion_borde : str
            Tipo de condición de borde
        num_snapshots : int
            Número de snapshots para guardar
        
        Retorna:
        --------
        dict : Diccionario con tiempos y soluciones
        """
        snapshots = {
            'tiempos': [],
            'soluciones': [],
            'x': self.x.copy()
        }
        
        # Guardar condición inicial
        snapshots['tiempos'].append(self.t)
        snapshots['soluciones'].append(self.u.copy())
        
        dt_snapshot = t_final / (num_snapshots - 1)
        t_snapshot_proximo = dt_snapshot
        
        while self.t < t_final:
            # Ajustar dt si es necesario para no pasar t_final
            dt_actual = min(dt, t_final - self.t)
            
            self.paso_tiempo_upwind(dt_actual, condicion_borde)
            
            # Guardar snapshot si corresponde
            if self.t >= t_snapshot_proximo - 1e-10:
                snapshots['tiempos'].append(self.t)
                snapshots['soluciones'].append(self.u.copy())
                t_snapshot_proximo += dt_snapshot
        
        return snapshots


def visualizar_evolucion(snapshots, a=1.0, titulo="Esquema Upwind - Advección 1D"):
    """
    Visualizar la evolución temporal de la solución
    
    Parámetros:
    -----------
    snapshots : dict
        Diccionario con tiempos y soluciones
    a : float or str
        Velocidad de advección (para información)
    titulo : str
        Título de la gráfica
    """
    fig, axes = plt.subplots(2, 2, figsize=(6, 5))
    axes = axes.flatten()
    
    x = snapshots['x']
    tiempos = snapshots['tiempos']
    soluciones = snapshots['soluciones']
    
    num_plots = min(4, len(soluciones))
    indices = np.linspace(0, len(soluciones) - 1, num_plots, dtype=int)
    
    for idx, plot_idx in enumerate(indices):
        ax = axes[idx]
        t = tiempos[plot_idx]
        u = soluciones[plot_idx]
        
        ax.plot(x, u, 'b-', linewidth=2, marker='o', markersize=4)
        ax.fill_between(x, u, alpha=0.3)
        ax.set_xlabel('x', fontsize=11)
        ax.set_ylabel('u(x,t)', fontsize=11)
        ax.set_title(f't = {t:.4f}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.1])
    
    a_str = 'variable' if callable(a) else f'{a}'
    plt.suptitle(titulo + f' (c = {a_str})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


def visualizar_comparacion_cfl(snapshots_list, labels, x):
    """
    Comparar soluciones con diferentes números de Courant
    
    Parámetros:
    -----------
    snapshots_list : list
        Lista de diccionarios de snapshots
    labels : list
        Etiquetas para cada simulación
    x : array
        Malla espacial
    """
    fig, axes = plt.subplots(2, 2, figsize=(6, 5))
    axes = axes.flatten()
    
    num_tiempos = len(snapshots_list[0]['tiempos'])
    indices = np.linspace(0, num_tiempos - 1, 4, dtype=int)
    
    for idx, time_idx in enumerate(indices):
        ax = axes[idx]
        t = snapshots_list[0]['tiempos'][time_idx]
        
        for snapshots, label in zip(snapshots_list, labels):
            u = snapshots['soluciones'][time_idx]
            ax.plot(snapshots['x'], u, marker='o', label=label, linewidth=2, markersize=4)
        
        ax.set_xlabel('x', fontsize=11)
        ax.set_ylabel('u(x,t)', fontsize=11)
        ax.set_title(f't = {t:.4f}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.1])
    
    plt.suptitle('Comparación de Número de Courant (CFL)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


def animar_evolucion(snapshots, a=1.0, titulo="Esquema Upwind - Advección 1D", guardar_archivo=None):
    """
    Crear una animación de la evolución temporal de la solución
    
    Parámetros:
    -----------
    snapshots : dict
        Diccionario con tiempos y soluciones
    a : float or str
        Velocidad de advección (para información)
    titulo : str
        Título de la animación
    guardar_archivo : str, optional
        Ruta para guardar la animación (ej: 'animacion.mp4')
    
    Retorna:
    --------
    fig, anim : Figure y FuncAnimation
    """
    fig, ax = plt.subplots(figsize=(6, 3.5))
    
    x = snapshots['x']
    tiempos = snapshots['tiempos']
    soluciones = snapshots['soluciones']
    
    # Crear línea inicial
    line, = ax.plot([], [], 'b-', linewidth=2.5, marker='o', markersize=5, label='u(x,t)')
    fill = ax.fill_between([], [], alpha=0.3)
    
    # Configurar ejes
    ax.set_xlabel('x', fontsize=12, fontweight='bold')
    ax.set_ylabel('u(x,t)', fontsize=12, fontweight='bold')
    ax.set_xlim([x.min(), x.max()])
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3)
    ax.set_facecolor('#f9f9f9')
    
    # Título dinámico
    title_text = ax.set_title('', fontsize=14, fontweight='bold')
    
    # Información adicional
    info_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, 
                        fontsize=11, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Leyenda
    ax.legend(loc='upper right', fontsize=11)
    
    def actualizar(frame):
        """Función para actualizar cada frame de la animación"""
        u = soluciones[frame]
        t = tiempos[frame]
        
        # Actualizar línea
        line.set_data(x, u)
        
        # Actualizar relleno
        ax.clear()
        ax.plot(x, u, 'b-', linewidth=2.5, marker='o', markersize=5, label='u(x,t)')
        ax.fill_between(x, u, alpha=0.3, color='blue')
        
        # Configurar ejes de nuevo
        ax.set_xlabel('x', fontsize=12, fontweight='bold')
        ax.set_ylabel('u(x,t)', fontsize=12, fontweight='bold')
        ax.set_xlim([x.min(), x.max()])
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f9f9f9')
        
        # Actualizar título
        a_str = 'variable' if callable(a) else f'{a}'
        ax.set_title(f'{titulo} (c = {a_str})', fontsize=14, fontweight='bold')
        
        # Actualizar información
        info = f'Tiempo: t = {t:.6f}\n'
        info += f'Masa: ∫u dx = {np.sum(u) * (snapshots["x"][1]-snapshots["x"][0]):.8f}\n'
        info += f'Frame: {frame + 1}/{len(soluciones)}'
        
        ax.text(0.02, 0.95, info, transform=ax.transAxes, 
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        ax.legend(loc='upper right', fontsize=11)
        
        return ax,
    
    # Crear animación
    anim = FuncAnimation(fig, actualizar, frames=len(soluciones),
                        interval=1000, blit=False, repeat=True)
    
    # Guardar si se proporciona ruta
    if guardar_archivo:
        try:
            anim.save(guardar_archivo, writer='ffmpeg', fps=10)
            print(f"   ✓ Animación guardada: {guardar_archivo}")
        except:
            try:
                anim.save(guardar_archivo, writer='pillow', fps=10)
                print(f"   ✓ Animación guardada (GIF): {guardar_archivo}")
            except Exception as e:
                print(f"   ⚠ No se pudo guardar la animación: {e}")
    
    plt.tight_layout()
    
    return fig, anim


# ============================================================================
# EJEMPLO DE USO Y DEMOSTRACIÓN
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("ESQUEMA DE VOLÚMENES FINITOS CON UPWIND PARA ADVECCIÓN 1D")
    print("="*70)
    
    # Parámetros del problema
    def a_variable1(x, t):
        return 0.5 + 0.4 * np.sin(np.pi * x)
    
    def a_variable2(x, t):
        return 0.5 * x

    x_min, x_max = 0, 10
    nx = 100
    a = 1  # velocidad de advección
    t_final = 10.0
    
    # Crear esquema
    print("\n1. Inicializando esquema...")
    fv = FiniteVolumeUpwind(x_min=x_min, x_max=x_max, nx=nx, a=a)
    
    # Condición inicial
    print("2. Estableciendo condición inicial (gaussiana)...")
    fv.condicion_inicial(tipo='gaussiana', x0=1, sigma=0.3)
    
    # Simulación con CFL óptimo (cercano a 0.9 para estabilidad)
    print("3. Ejecutando simulación...")
    dt = 0.9 * fv.dx / abs(5)  # CFL = 0.8 < 1
    courant = abs(a) * dt / fv.dx
    print(f"   - Espaciamiento: dx = {fv.dx:.6f}")
    print(f"   - Paso de tiempo: dt = {dt:.6f}")
    print(f"   - Número de Courant (CFL): λ = {courant:.6f}")
    print(f"   - Tiempo final: t_final = {t_final}")
    
    snapshots1 = fv.integrar(t_final=t_final, dt=dt, condicion_borde='dirichlet', num_snapshots=5)
    
    print(f"   ✓ Simulación completada en t = {fv.t:.4f}")


    # Análisis de propiedades
    print("\n4. Análisis del esquema:")
    print(f"   - Tipo: Upwind (flujo a favor del viento)")
    print(f"   - Orden espacial: O(dx)")
    print(f"   - Orden temporal: O(dt)")
    print(f"   - Tipo: Explícito (Forward Euler en tiempo)")
    print(f"   - Condición de estabilidad: |CFL| ≤ 1")
    print(f"   - Propiedad: Disipativo (reduce oscilaciones)")
    
    # Verificar conservación
    u_inicial = snapshots1['soluciones'][0]
    u_final = snapshots1['soluciones'][-1]
    masa_inicial = np.sum(u_inicial) * fv.dx
    masa_final = np.sum(u_final) * fv.dx
    
    print(f"\n5. Verificación de propiedades:")
    print(f"   - Masa inicial: {masa_inicial:.8f}")
    print(f"   - Masa final: {masa_final:.8f}")
    print(f"   - Diferencia relativa: {abs(masa_final - masa_inicial)/masa_inicial * 100:.6f}%")
    
    # Visualización
    print("\n6. Generando visualizaciones...")
    fig1 = visualizar_evolucion(snapshots1, a=a)
    plt.savefig('evolucion_temporal.png', dpi=150, bbox_inches='tight')
    print("   ✓ Gráfica guardada: evolucion_temporal.png")
    
    # Comparación con diferentes CFL
    print("\n7. Comparando diferentes números de Courant...")
    
    snapshots_cfl = []
    labels_cfl = []
    
    for cfl_factor in [0.8, 1, 1.2]:
        fv_temp = FiniteVolumeUpwind(x_min=x_min, x_max=x_max, nx=nx, a=a)
        fv_temp.condicion_inicial(tipo='cuadrada', x0=0.3, sigma=0.05)
        dt_temp = cfl_factor * fv_temp.dx / abs(a)
        snapshots_temp = fv_temp.integrar(t_final=t_final, dt=dt_temp, 
                                          condicion_borde='dirichlet', num_snapshots=5)
        snapshots_cfl.append(snapshots_temp)
        labels_cfl.append(f'CFL = {cfl_factor:.2f}')
    
    fig2 = visualizar_comparacion_cfl(snapshots_cfl, labels_cfl, snapshots_cfl[0]['x'])
    plt.savefig('comparacion_cfl.png', dpi=150, bbox_inches='tight')
    print("   ✓ Gráfica guardada: comparacion_cfl.png")
    
    # Crear animación
    print("\n8. Generando animación...")
    fig_anim, anim = animar_evolucion(snapshots1, a=a, 
                                       titulo="Esquema Upwind - Advección 1D",
                                       guardar_archivo="animacion_upwind.mp4")
    plt.savefig('snapshot_animacion.png', dpi=150, bbox_inches='tight')
    print("   ✓ Screenshot de animación: snapshot_animacion.png")
    
    print("\n" + "="*70)
    print("SIMULACIÓN COMPLETADA EXITOSAMENTE")
    print("="*70)
    print("\nArchivos generados:")
    print("  - evolucion_temporal.png (4 snapshots de la evolución)")
    print("  - comparacion_cfl.png (comparación de números de Courant)")
    print("  - snapshot_animacion.png (frame de la animación)")
    print("  - animacion_upwind.mp4 (video de la animación)")
    print("\n¡Haz clic en la ventana de animación para verla en movimiento!")
    
    plt.show()
