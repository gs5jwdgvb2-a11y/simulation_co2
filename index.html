import faulthandler; faulthandler.enable()

import sys
import collections
import numpy as np
import CoolProp.CoolProp as CP
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QGridLayout, QLabel, QGroupBox, 
                             QTableWidget, QTableWidgetItem, QHeaderView, 
                             QRadioButton, QButtonGroup, QSlider, QPushButton)
from PyQt6.QtCore import Qt, QTimer
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

class SCO2AdvancedDynamicModel:
    def __init__(self):
        self.fluid = "CarbonDioxide"
        self.P = 12.0e6
        self.T_cold_target = 5.0 + 273.15
        self.T_hot_target = 35.0 + 273.15
        self.V_flow = 0.7 / 3600
        self.D_pipe, self.D_outer = 0.030, 0.042
        self.recup_eff, self.rho_steel, self.Cp_steel = 0.75, 7900.0, 500.0
        self.alpha_fluid, self.T_env = 1500.0, 20.0 + 273.15
        self.L_cooler, self.L_heater, self.L_recup, self.L_piping = 2.0, 2.0, 1.5, 9.5
        self.recup_enabled = False  # переключается из GUI
        self.tau_ramp = 60.0  # желаемое время выхода стенки на режим, с
        self.reset_simulation()

    def reset_simulation(self):
        self.N_nodes, self.elapsed_time = 10, 0.0
        self.T_wall_h = np.ones(self.N_nodes) * self.T_env
        self.T_fluid_h = np.ones(self.N_nodes) * self.T_env
        self.T_wall_c = np.ones(self.N_nodes) * self.T_env
        self.T_fluid_c = np.ones(self.N_nodes) * self.T_env
        self.time_history, self.T_hot_out_history, self.T_cold_out_history, self.T_preheat_history = [], [], [], []
        self.max_power_heater, self.max_power_cooler = 0.0, 0.0
        # Транспортные задержки обвязки (каждая половина трассы)
        area_internal = np.pi * self.D_pipe ** 2 / 4
        u = self.V_flow / area_internal
        n_delay = max(1, int(round((self.L_piping / 2) / (u * 0.5))))
        self.delay_hot = collections.deque([self.T_env] * n_delay, maxlen=n_delay)
        self.delay_cold = collections.deque([self.T_env] * n_delay, maxlen=n_delay)

        def _h(self, T):
            return CP.PropsSI("H", "P", self.P, "T", T, self.fluid)

        def _recup_pair(self, T_hot_in, T_cold_in):
            """Симметричный рекуператор: горячий поток охлаждается, холодный греется на одну и ту же дельту энтальпии."""
            try:
                h_h, h_c = self._h(T_hot_in), self._h(T_cold_in)
                dh = self.recup_eff * (h_h - h_c)
                T_hot_out = CP.PropsSI("T", "P", self.P, "H", h_h - dh, self.fluid)
                T_cold_out = CP.PropsSI("T", "P", self.P, "H", h_c + dh, self.fluid)
                return T_hot_out, T_cold_out
            except Exception:
                return T_hot_in, T_cold_in


    def single_step(self, dt=0.5):
        try:
            rho_cold = CP.PropsSI("D", "P", self.P, "T", self.T_cold_target, self.fluid)
            h_cold = CP.PropsSI("H", "P", self.P, "T", self.T_cold_target, self.fluid)
            h_hot = CP.PropsSI("H", "P", self.P, "T", self.T_hot_target, self.fluid)
            m_flow = self.V_flow * rho_cold
            area_internal = np.pi * (self.D_pipe ** 2) / 4
            area_metal = np.pi * (self.D_outer ** 2 - self.D_pipe ** 2) / 4
            dx_h, dx_c = self.L_heater / self.N_nodes, self.L_cooler / self.N_nodes
            m_steel_node_h = area_metal * dx_h * self.rho_steel
            m_steel_node_c = area_metal * dx_c * self.rho_steel
            F_heat_node_h, F_heat_node_c = np.pi * self.D_pipe * dx_h, np.pi * self.D_pipe * dx_c

            # --- входы секций из обвязки (чистая транспортная задержка) ---
            T_from_heater_line = self.delay_hot[0]  # горячая линия -> охладитель
            T_from_cooler_line = self.delay_cold[0]  # холодная линия -> нагреватель
            if self.recup_enabled:
                T_cooler_in, T_heater_in = self._recup_pair(T_from_heater_line, T_from_cooler_line)
            else:
                T_cooler_in, T_heater_in = T_from_heater_line, T_from_cooler_line

            # --- НАГРЕВАТЕЛЬ ---
            current_power_heater = 0.0
            for i in range(self.N_nodes):
                T_f_in = T_heater_in if i == 0 else self.T_fluid_h[i - 1]
                try:
                    Cp_f = CP.PropsSI("Cpmass", "P", self.P, "T", self.T_fluid_h[i], self.fluid)
                    rho_f = CP.PropsSI("D", "P", self.P, "T", self.T_fluid_h[i], self.fluid)
                except Exception:
                    Cp_f, rho_f = 2500.0, 800.0  # правдоподобный запас для sCO2 @ 12 МПа
                m_fluid_node = area_internal * dx_h * rho_f
                dQ_fluid = self.alpha_fluid * F_heat_node_h * (self.T_wall_h[i] - self.T_fluid_h[i])
                dQ_ramp = m_steel_node_h * self.Cp_steel * (self.T_hot_target - self.T_wall_h[i]) / self.tau_ramp
                Q_peltier = max(0.0, dQ_fluid + dQ_ramp)
                current_power_heater += Q_peltier
                self.T_wall_h[i] += (Q_peltier - dQ_fluid) * dt / (m_steel_node_h * self.Cp_steel)
                a = m_flow * dt / (m_fluid_node + m_flow * dt)  # всегда < 1
                self.T_fluid_h[i] += a * (T_f_in - self.T_fluid_h[i]) + dQ_fluid * dt / (m_fluid_node * Cp_f)

            # --- ОХЛАДИТЕЛЬ ---
            current_power_cooler = 0.0
            for i in range(self.N_nodes):
                T_f_in = T_cooler_in if i == 0 else self.T_fluid_c[i - 1]
                try:
                    Cp_f = CP.PropsSI("Cpmass", "P", self.P, "T", self.T_fluid_c[i], self.fluid)
                    rho_f = CP.PropsSI("D", "P", self.P, "T", self.T_fluid_c[i], self.fluid)
                except Exception:
                    Cp_f, rho_f = 2500.0, 800.0
                m_fluid_node = area_internal * dx_c * rho_f
                dQ_fluid = self.alpha_fluid * F_heat_node_c * (self.T_fluid_c[i] - self.T_wall_c[i])
                dQ_ramp = m_steel_node_c * self.Cp_steel * (self.T_wall_c[i] - self.T_cold_target) / self.tau_ramp
                Q_peltier = max(0.0, dQ_fluid + dQ_ramp)
                current_power_cooler += Q_peltier
                self.T_wall_c[i] -= (Q_peltier - dQ_fluid) * dt / (m_steel_node_c * self.Cp_steel)
                a = m_flow * dt / (m_fluid_node + m_flow * dt)
                self.T_fluid_c[i] += a * (T_f_in - self.T_fluid_c[i]) - dQ_fluid * dt / (m_fluid_node * Cp_f)

            # --- выброс в обвязку ПОСЛЕ расчёта обеих секций ---
            self.delay_hot.append(self.T_fluid_h[-1])
            self.delay_cold.append(self.T_fluid_c[-1])

            if current_power_heater > self.max_power_heater: self.max_power_heater = current_power_heater
            if current_power_cooler > self.max_power_cooler: self.max_power_cooler = current_power_cooler

            self.elapsed_time += dt
            self.time_history.append(self.elapsed_time)
            self.T_hot_out_history.append(self.T_fluid_h[-1] - 273.15)
            self.T_cold_out_history.append(self.T_fluid_c[-1] - 273.15)
            self.T_preheat_history.append(T_heater_in - 273.15)  # вход нагревателя = выход рекуператора

            total_mass_steel = area_metal * (
                    self.L_cooler + self.L_heater + self.L_recup + self.L_piping) * self.rho_steel
            v_internal_l = (area_internal * (self.L_cooler + self.L_heater + self.L_recup + self.L_piping)) * 1000

            return {
                    'm_flow': m_flow,
                    'Q_stat_base_kW': (m_flow * (h_hot - h_cold)) / 1000.0,
                    'Q_heater_steady_kW': current_power_heater / 1000.0,
                    'Q_heater_peak_kW': self.max_power_heater / 1000.0,
                    'Q_cooler_steady_kW': current_power_cooler / 1000.0,
                    'Q_cooler_peak_kW': self.max_power_cooler / 1000.0,
                    'v_internal_l': v_internal_l,
                    'mass_steel_kg': total_mass_steel,
                    'rho_cold': rho_cold,
                    'success': True
                    }
        except Exception as e:
            print(f"Ошибка шага дифф. расчета sCO2: {e}")
            return {'success': False}

class DynamicChartsCanvas(FigureCanvas):
    def __init__(self):
        fig = Figure(figsize=(6, 6), facecolor='#ffffff')
        super().__init__(fig)
        
        self.ax_hot = fig.add_subplot(311)
        self.ax_cold = fig.add_subplot(312)
        self.ax_recup = fig.add_subplot(313)
        
        fig.tight_layout(pad=3.0)
        self.setup_axes()

    def setup_axes(self):
        self.ax_hot.set_title("Зона Нагрева Пельтье (Выход флюида)", fontsize=9, weight='bold')
        self.ax_hot.set_ylabel("T, °C", fontsize=8)
        self.ax_hot.grid(True, linestyle='--', alpha=0.5)

        self.ax_cold.set_title("Зона Охлаждения Пельтье (Выход флюида)", fontsize=9, weight='bold')
        self.ax_cold.set_ylabel("T, °C", fontsize=8)
        self.ax_cold.grid(True, linestyle='--', alpha=0.5)

        self.ax_recup.set_title("Выход из рекуператора (Преднагрев)", fontsize=9, weight='bold')
        self.ax_recup.set_xlabel("Время симуляции, сек", fontsize=8)
        self.ax_recup.set_ylabel("T, °C", fontsize=8)
        self.ax_recup.grid(True, linestyle='--', alpha=0.5)

    def update_plots(self, time_data, hot_data, cold_data, recup_data, mode):
        if len(time_data) == 0:
            return

        self.ax_hot.lines.clear = []
        self.ax_cold.lines.clear = []
        self.ax_recup.lines.clear = []

        self.ax_hot.plot(time_data, hot_data, color='#dc3545', linewidth=2)
        self.ax_cold.plot(time_data, cold_data, color='#007bff', linewidth=2)
        
        if mode == "recup":
            self.ax_recup.plot(time_data, recup_data, color='#ffc107', linewidth=2)
        else:
            self.ax_recup.text(0.5, 0.5, "Рекуператор отключен", ha='center', va='center', 
                               color='gray', transform=self.ax_recup.transAxes, weight='bold')

        for ax in [self.ax_hot, self.ax_cold, self.ax_recup]:
            ax.set_xlim(0, max(10, time_data[-1]))
            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)

        self.draw()

class SCO2SchedulerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = SCO2AdvancedDynamicModel()
        self.active_mode = "base"

        self.timer = QTimer()
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.simulation_loop)
        self.time_scale = 100  # 1 секунда реального времени = 5 секунд симуляции

        self.initUI()
        self.reset_and_restart()

    def initUI(self):
        self.setWindowTitle("Анимированный симулятор переходных процессов sCO2")
        self.setGeometry(100, 100, 1200, 750)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        left_panel = QVBoxLayout()
        main_layout.addLayout(left_panel, stretch=2)

        self.canvas = DynamicChartsCanvas()
        main_layout.addWidget(self.canvas, stretch=3)

        btn_group_box = QGroupBox("Управление симуляцией")
        btn_layout = QHBoxLayout()
        self.btn_reset = QPushButton("Перезапуск стенда")
        self.btn_reset.clicked.connect(self.reset_and_restart)
        btn_layout.addWidget(self.btn_reset)
        btn_group_box.setLayout(btn_layout)
        left_panel.addWidget(btn_group_box)

        mode_group = QGroupBox("Конфигурация стенда")
        mode_layout = QHBoxLayout()
        self.radio_base = QRadioButton("Базовая схема")
        self.radio_recup = QRadioButton("Рекуперативная схема")
        self.radio_base.setChecked(True)

        self.btn_group = QButtonGroup(self)
        self.btn_group.addButton(self.radio_base)
        self.btn_group.addButton(self.radio_recup)
        mode_layout.addWidget(self.radio_base)
        mode_layout.addWidget(self.radio_recup)
        mode_group.setLayout(mode_layout)
        left_panel.addWidget(mode_group)

        controls_group = QGroupBox("Параметры эксперимента")
        controls_layout = QGridLayout()

        controls_layout.addWidget(QLabel("Температура холодной зоны (°C):"), 0, 0)
        self.lbl_t_cold = QLabel("5")
        self.slider_t_cold = QSlider(Qt.Orientation.Horizontal)
        self.slider_t_cold.setRange(1, 25)
        self.slider_t_cold.setValue(5)
        controls_layout.addWidget(self.slider_t_cold, 0, 1)
        controls_layout.addWidget(self.lbl_t_cold, 0, 2)

        controls_layout.addWidget(QLabel("Температура горячей зоны (°C):"), 1, 0)
        self.lbl_t_hot = QLabel("35")
        self.slider_t_hot = QSlider(Qt.Orientation.Horizontal)
        self.slider_t_hot.setRange(31, 70)
        self.slider_t_hot.setValue(35)
        controls_layout.addWidget(self.slider_t_hot, 1, 1)
        controls_layout.addWidget(self.lbl_t_hot, 1, 2)

        controls_layout.addWidget(QLabel("Объемный расход (м³/ч):"), 2, 0)
        self.lbl_v_flow = QLabel("0.7")
        self.slider_v_flow = QSlider(Qt.Orientation.Horizontal)
        self.slider_v_flow.setRange(1, 30)
        self.slider_v_flow.setValue(7)
        controls_layout.addWidget(self.slider_v_flow, 2, 1)
        controls_layout.addWidget(self.lbl_v_flow, 2, 2)

        controls_group.setLayout(controls_layout)
        left_panel.addWidget(controls_group)

        self.table = QTableWidget(9, 2)
        self.table.setHorizontalHeaderLabels(["Параметр динамики", "Текущее значение"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        left_panel.addWidget(self.table)

        self.slider_t_cold.valueChanged.connect(self.on_param_changed)
        self.slider_t_hot.valueChanged.connect(self.on_param_changed)
        self.slider_v_flow.valueChanged.connect(self.on_param_changed)
        self.radio_base.toggled.connect(self.on_mode_changed)
        self.radio_recup.toggled.connect(self.on_mode_changed)

    def reset_and_restart(self):
        self.timer.stop()
        self.model.reset_simulation()
        self.timer.start()

    def on_param_changed(self):
        tc = float(self.slider_t_cold.value())
        th = float(self.slider_t_hot.value())

        if abs(th - 30.98) < 0.05: th += 0.05

        vf = self.slider_v_flow.value() / 10.0

        self.lbl_t_cold.setText(str(int(tc)))
        self.lbl_t_hot.setText(f"{th:.2f}" if abs(th - 30.98) < 0.1 else str(int(th)))
        self.lbl_v_flow.setText(f"{vf:.1f}")

        self.model.T_cold_target = tc + 273.15
        self.model.T_hot_target = th + 273.15
        self.model.V_flow = vf / 3600

        self.reset_and_restart()

    def on_mode_changed(self):
        self.active_mode = "base" if self.radio_base.isChecked() else "recup"
        self.reset_and_restart()

    def simulation_loop(self):
        for _ in range(self.time_scale):
            res = self.model.single_step(dt=0.5)
            if not res['success']:
                return

        self.canvas.update_plots(
            self.model.time_history,
            self.model.T_hot_out_history,
            self.model.T_cold_out_history,
            self.model.T_preheat_history,
            self.active_mode
        )

        metrics = [
            ("Время симуляции пуска", f"{self.model.elapsed_time:.1f} сек"),
            ("Массовый расход контура", f"{res['m_flow']:.4f} кг/с"),
            ("Теоретическая стац. мощность", f"{res['Q_stat_base_kW']:.2f} кВт"),
            (" Нагреватель: ТЕКУЩАЯ мощность", f"{res['Q_heater_steady_kW']:.2f} кВт"),
            (" Нагреватель: МАКС. мощность пуска", f"{res['Q_heater_peak_kW']:.2f} кВт"),
            (" Охладитель: ТЕКУЩАЯ мощность", f"{res['Q_cooler_steady_kW']:.2f} кВт"),
            (" Охладитель: МАКС. мощность пуска", f"{res['Q_cooler_peak_kW']:.2f} кВт"),
            ("Общая масса стали стенда", f"{res['mass_steel_kg']:.1f} кг"),
            ("Внутренний объем sCO2", f"{res['v_internal_l']:.2f} л")
        ]
        for row, (param, val) in enumerate(metrics):
            self.table.setItem(row, 0, QTableWidgetItem(param))
            self.table.setItem(row, 1, QTableWidgetItem(val))


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = SCO2SchedulerApp()
    window.show()
    sys.exit(app.exec())
