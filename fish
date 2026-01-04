import math
import random
import numpy as np
import pygame

# -----------------------------
# Config
# -----------------------------
W, H = 720, 720
CENTER = np.array([W / 2, H / 2], dtype=float)

FPS = 60
DT = 1.0 / FPS

# Visual / sim
ARENA_R = 300
WALL_THICKNESS = 8
MAX_SPEED = 170.0
TURN_RATE = 3.4  # rad/s
MAX_STEPS = 22 * FPS  # ~22s por generación

# Population / evolution
N_FISH = 220
ELITE_FRAC = 0.22
MUTATION_STD = 0.08

# Predator (1 bola)
DANGER_R = 24
DANGER_SPEED = 140.0

# --- NUEVAS FEATURES ---
ENABLE_FOOD = True
ENABLE_ENERGY = True
ENABLE_FOV = False  # visión limitada (opcional)

# Food
N_FOOD = 18
FOOD_R = 6
FOOD_RESPAWN = True
FOOD_REWARD = 18.0  # recompensa al comer (fitness)

# Energy
ENERGY_MAX = 12.0
ENERGY_DRAIN_BASE = 0.22          # coste base por existir
ENERGY_DRAIN_THRUST = 1.10        # coste por acelerar
ENERGY_DRAIN_TURN = 0.18          # coste por girar
ENERGY_REGEN_IDLE = 0.08          # regen si NO empuja (opcional)
ENERGY_DEATH_PENALTY = 90.0       # castigo si se queda sin energía

# Field of View (si ENABLE_FOV = True)
FOV_DEG = 130
FOV_RAD = math.radians(FOV_DEG)

SEED = None
if SEED is not None:
    random.seed(SEED)
    np.random.seed(SEED)


# -----------------------------
# Helpers
# -----------------------------
def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a

def rand_point_in_arena(r_max=0.95):
    # punto aleatorio dentro del círculo (evita pared)
    ang = random.uniform(0, 2 * math.pi)
    rad = math.sqrt(random.uniform(0.0, 1.0)) * ARENA_R * r_max
    return CENTER + rad * np.array([math.cos(ang), math.sin(ang)], dtype=float)

def in_fov(rel_angle: float) -> bool:
    # si no hay FOV, siempre ve
    if not ENABLE_FOV:
        return True
    return abs(rel_angle) <= (FOV_RAD / 2)


# -----------------------------
# Mini red neuronal (MLP)
# -----------------------------
class Brain:
    """
    Inputs (12) si food+energy activados:
    0 dist_to_wall_n
    1 sin(angle_to_center), 2 cos(angle_to_center)
    3 sin(angle_to_danger), 4 cos(angle_to_danger), 5 dist_to_danger_n
    6 sin(angle_to_food),   7 cos(angle_to_food),   8 dist_to_food_n
    9 speed_n
    10 energy_n
    11 bias

    Outputs (2): [turn, thrust]
    """
    def __init__(self, n_in=12, n_hidden=14, n_out=2, weights=None):
        self.n_in = n_in
        self.n_hidden = n_hidden
        self.n_out = n_out

        if weights is None:
            self.W1 = np.random.randn(n_hidden, n_in) * (1 / math.sqrt(n_in))
            self.b1 = np.zeros((n_hidden,))
            self.W2 = np.random.randn(n_out, n_hidden) * (1 / math.sqrt(n_hidden))
            self.b2 = np.zeros((n_out,))
        else:
            self.W1, self.b1, self.W2, self.b2 = weights

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = np.tanh(self.W1 @ x + self.b1)
        y = np.tanh(self.W2 @ h + self.b2)
        return y

    def copy(self):
        return Brain(
            n_in=self.n_in, n_hidden=self.n_hidden, n_out=self.n_out,
            weights=(self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy())
        )

    def mutate(self, std=MUTATION_STD):
        self.W1 += np.random.randn(*self.W1.shape) * std
        self.b1 += np.random.randn(*self.b1.shape) * std
        self.W2 += np.random.randn(*self.W2.shape) * std
        self.b2 += np.random.randn(*self.b2.shape) * std


# -----------------------------
# Fish agent
# -----------------------------
class Fish:
    def __init__(self, brain: Brain):
        self.pos = rand_point_in_arena(r_max=0.60)
        self.vel = np.zeros(2, dtype=float)
        self.heading = random.uniform(-math.pi, math.pi)

        self.brain = brain
        self.alive = True
        self.fitness = 0.0

        self.time_alive = 0.0
        self.turn_accum = 0.0

        self.energy = ENERGY_MAX if ENABLE_ENERGY else 0.0

    def sense(self, danger_pos: np.ndarray, foods: list[np.ndarray]) -> np.ndarray:
        # 0) wall
        to_center = CENTER - self.pos
        dist_center = np.linalg.norm(to_center)
        dist_to_wall = max(0.0, (ARENA_R - dist_center))
        dist_to_wall_n = np.clip(dist_to_wall / ARENA_R, 0.0, 1.0)

        # 1-2) angle to center (relative)
        ang_center = math.atan2(to_center[1], to_center[0])
        rel_center = wrap_angle(ang_center - self.heading)

        # 3-5) danger
        to_danger = danger_pos - self.pos
        dist_danger = np.linalg.norm(to_danger)
        dist_danger_n = np.clip(dist_danger / (ARENA_R * 1.2), 0.0, 1.0)
        ang_danger = math.atan2(to_danger[1], to_danger[0])
        rel_danger = wrap_angle(ang_danger - self.heading)

        # aplicar FOV (si no lo ve, lo “desconoce”)
        if not in_fov(rel_danger):
            rel_danger = 0.0
            dist_danger_n = 1.0

        # 6-8) nearest food
        rel_food = 0.0
        dist_food_n = 1.0
        if ENABLE_FOOD and foods:
            # nearest pellet
            best_d = 1e9
            best_vec = None
            for p in foods:
                v = p - self.pos
                d = float(np.linalg.norm(v))
                if d < best_d:
                    best_d = d
                    best_vec = v
            if best_vec is not None:
                dist_food_n = np.clip(best_d / (ARENA_R * 1.2), 0.0, 1.0)
                ang_food = math.atan2(best_vec[1], best_vec[0])
                rel_food = wrap_angle(ang_food - self.heading)
                if not in_fov(rel_food):
                    rel_food = 0.0
                    dist_food_n = 1.0

        # 9) speed
        speed = np.linalg.norm(self.vel)
        speed_n = np.clip(speed / MAX_SPEED, 0.0, 1.0)

        # 10) energy
        energy_n = 1.0
        if ENABLE_ENERGY:
            energy_n = np.clip(self.energy / ENERGY_MAX, 0.0, 1.0)

        # 11) bias
        x = np.array([
            dist_to_wall_n,
            math.sin(rel_center), math.cos(rel_center),
            math.sin(rel_danger), math.cos(rel_danger), dist_danger_n,
            math.sin(rel_food),   math.cos(rel_food),   dist_food_n,
            speed_n,
            energy_n,
            1.0
        ], dtype=float)

        return x

    def step(self, danger_pos: np.ndarray, foods: list[np.ndarray], dt: float):
        if not self.alive:
            return

        x = self.sense(danger_pos, foods)
        out = self.brain.forward(x)
        turn = float(out[0])    # [-1,1]
        thrust = float(out[1])  # [-1,1]

        # -------- Energy model --------
        if ENABLE_ENERGY:
            # solo gastamos por empuje positivo (acelerar)
            thrust_pos = max(0.0, thrust)

            # drenaje
            self.energy -= dt * (ENERGY_DRAIN_BASE
                                 + ENERGY_DRAIN_THRUST * thrust_pos
                                 + ENERGY_DRAIN_TURN * abs(turn))

            # regen suave si no empuja
            if thrust_pos < 0.05:
                self.energy += dt * ENERGY_REGEN_IDLE

            self.energy = float(np.clip(self.energy, 0.0, ENERGY_MAX))

            # si está sin energía: muere (drama visual y aprendizaje rápido)
            if self.energy <= 0.0:
                self.alive = False
                self.fitness -= ENERGY_DEATH_PENALTY
                return

            # limita el empuje cuando está cansado
            fatigue = self.energy / ENERGY_MAX
            thrust_pos *= fatigue
        else:
            thrust_pos = max(0.0, thrust)

        # -------- Movement --------
        self.heading += turn * TURN_RATE * dt
        self.turn_accum += abs(turn) * dt

        forward = np.array([math.cos(self.heading), math.sin(self.heading)], dtype=float)

        # Aceleración: siempre un mínimo para que se muevan (pero modulada por thrust)
        accel = forward * (220.0 * (0.25 + 0.75 * thrust_pos))
        self.vel += accel * dt

        # Fricción
        self.vel *= (0.985 ** (dt * FPS))

        # Clamp speed
        speed = np.linalg.norm(self.vel)
        if speed > MAX_SPEED:
            self.vel = self.vel / (speed + 1e-9) * MAX_SPEED

        self.pos += self.vel * dt

        # -------- Collisions --------
        # Wall
        to_center = self.pos - CENTER
        dist = np.linalg.norm(to_center)
        if dist >= ARENA_R:
            self.alive = False
            self.fitness -= 60.0
            return

        # Danger
        if np.linalg.norm(self.pos - danger_pos) <= (DANGER_R + 3):
            self.alive = False
            self.fitness -= 120.0
            return

        # -------- Food eat --------
        if ENABLE_FOOD and foods:
            # si toca una comida, se la come
            for i in range(len(foods) - 1, -1, -1):
                if np.linalg.norm(self.pos - foods[i]) <= (FOOD_R + 4):
                    self.fitness += FOOD_REWARD
                    if ENABLE_ENERGY:
                        self.energy = min(ENERGY_MAX, self.energy + 4.0)
                    if FOOD_RESPAWN:
                        foods[i] = rand_point_in_arena(r_max=0.90)
                    else:
                        foods.pop(i)

        # -------- Fitness shaping --------
        self.time_alive += dt
        self.fitness += 1.0 * dt  # vivir

        # mantenerse lejos del peligro (suave)
        d = np.linalg.norm(self.pos - danger_pos)
        self.fitness += 0.35 * (d / ARENA_R) * dt

        # castigo por trompos
        self.fitness -= 0.06 * (self.turn_accum) * dt


# -----------------------------
# Evolution
# -----------------------------
def evolve(population):
    population.sort(key=lambda f: f.fitness, reverse=True)
    elite_n = max(2, int(len(population) * ELITE_FRAC))
    elites = population[:elite_n]

    new_pop = []

    # Copiar parte de la élite sin mutación
    for e in elites[: max(1, elite_n // 6)]:
        new_pop.append(Fish(e.brain.copy()))

    # Resto: élite + mutación
    while len(new_pop) < len(population):
        parent = random.choice(elites)
        child = parent.brain.copy()
        child.mutate(std=MUTATION_STD * random.uniform(0.7, 1.3))
        new_pop.append(Fish(child))

    return new_pop, elites[0].fitness, elite_n


# -----------------------------
# Drawing
# -----------------------------
def fish_color(fish: Fish):
    t = 1 / (1 + math.exp(-0.08 * (fish.fitness - 6)))
    r = int(255 * (1 - t))
    g = int(255 * t)
    b = 40
    return (r, g, b)

def draw_fish(screen, fish: Fish):
    if not fish.alive:
        return

    p = fish.pos
    ang = fish.heading
    forward = np.array([math.cos(ang), math.sin(ang)])
    right = np.array([math.cos(ang + math.pi / 2), math.sin(ang + math.pi / 2)])

    size = 8
    tip = p + forward * size * 1.7
    left = p - forward * size * 0.8 + right * size * 0.9
    rightp = p - forward * size * 0.8 - right * size * 0.9

    pts = [(tip[0], tip[1]), (left[0], left[1]), (rightp[0], rightp[1])]
    pygame.draw.polygon(screen, fish_color(fish), pts)

def draw_food(screen, foods):
    if not ENABLE_FOOD:
        return
    for p in foods:
        pygame.draw.circle(screen, (120, 255, 140), p.astype(int), FOOD_R)

def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("AI Fish Evolution (Food + Energy)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 22)
    font2 = pygame.font.SysFont("Arial", 16)

    fishes = [Fish(Brain()) for _ in range(N_FISH)]
    generation = 1

    # Danger moves in a circle
    danger_angle = 0.0
    danger_pos = CENTER + np.array([ARENA_R * 0.45, 0.0])

    # Food pellets
    foods = [rand_point_in_arena(r_max=0.90) for _ in range(N_FOOD)] if ENABLE_FOOD else []

    steps = 0
    best_fit = 0.0
    elite_n = int(N_FISH * ELITE_FRAC)

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        dt = min(dt, 1.0 / 30.0)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # Move danger
        danger_angle += (DANGER_SPEED / ARENA_R) * dt
        danger_pos = CENTER + np.array([
            math.cos(danger_angle),
            math.sin(danger_angle)
        ]) * (ARENA_R * 0.58)

        # Step fishes
        alive_count = 0
        for f in fishes:
            f.step(danger_pos, foods, dt)
            if f.alive:
                alive_count += 1

        steps += 1

        # End of generation
        if steps >= MAX_STEPS or alive_count <= max(2, N_FISH // 50):
            fishes, best_fit, elite_n = evolve(fishes)
            generation += 1
            steps = 0
            danger_angle = random.uniform(0, 2 * math.pi)

            # reset food for fairness (opcional, pero queda bien)
            if ENABLE_FOOD:
                foods = [rand_point_in_arena(r_max=0.90) for _ in range(N_FOOD)]

        # Draw
        screen.fill((8, 8, 10))

        # Arena
        pygame.draw.circle(screen, (230, 230, 230), CENTER.astype(int), ARENA_R, WALL_THICKNESS)

        # Food
        draw_food(screen, foods)

        # Danger
        pygame.draw.circle(screen, (240, 240, 240), danger_pos.astype(int), DANGER_R, 2)

        # Fishes
        for f in fishes:
            draw_fish(screen, f)

        # Text overlay
        title = font.render("AI fish evolve: survive + eat + manage energy", True, (240, 240, 240))
        screen.blit(title, (20, 18))

        gen_text = font.render(f"Generation: {generation}", True, (240, 240, 240))
        screen.blit(gen_text, (20, 48))

        info = font2.render(
            f"Alive: {sum(1 for f in fishes if f.alive)}/{N_FISH} | "
            f"Best fitness (prev): {best_fit:.2f} | Elite: {elite_n} | "
            f"Food: {len(foods)} | FOV: {'ON' if ENABLE_FOV else 'OFF'}",
            True, (200, 200, 200)
        )
        screen.blit(info, (20, H - 28))

        pygame.display.flip()

    pygame.quit()

if __name__ == "__main__":
    main()
