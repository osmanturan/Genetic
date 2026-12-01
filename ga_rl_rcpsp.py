# Auto-generated from ga_rl_rcpsp_cell.json
# Review this file before running it as a script.

# ------------------------------------------------------------------
# Notebook code cell 0
# ------------------------------------------------------------------
# -*- coding: utf-8 -*-
"""
GA-RL for the Resource-Constrained Project Scheduling Problem (RCPSP)
=====================================================================
Cleaned and reproducibility-oriented revision of
`GA+RL_Folder_run_V2_realproject (1).py`.

The algorithmic identity of the original method is preserved:
  * permutation (activity-list) encoding,
  * serial schedule generation scheme (SSGS) decoding,
  * tournament selection (k = 3), order crossover (OX), swap mutation,
  * order-preserving precedence repair,
  * elitism (2 individuals),
  * average pairwise normalized Kendall-tau population diversity,
  * a tabular Q-learning controller with state (diversity bin,
    best-change sign, mutation-rate bin), actions {decrease, keep,
    increase}, joint multiplicative/additive updates of mu and cr,
    reward = 0.5 * improvement + 0.5 * diversity change (with normalization), and an
    adaptive epsilon-greedy exploration schedule.

Changes relative to the original script (all transparent, none alter
the algorithm itself):

  FIXES
  -----
  F1. `rl_interval` function argument is now actually used inside the
      generation loop (the original tested against the global constant
      RL_INTERVAL, so the interface parameter had no effect).
  F2. `prev_diversity` is now a local variable instead of a function
      attribute, so state does not leak between instances in batch runs.
  F3. The broken helper `run_multiple_tests` (it passed alpha/gamma/
      epsilon to a function that did not accept them and treated the
      returned dict as a scalar) is removed; `run_many_seeds` below is
      the supported multi-seed entry point and alpha/gamma/epsilon are
      now genuine parameters of `run_ga_with_rl`.
  F4. Output CSV names are derived from the actual run configuration
      (no hard-coded "_300" suffix).

  ADDITIONS (reporting / experimental design only)
  ------------------------------------------------
  A1. `control_mode` switch: "none" (matched static-GA baseline; the
      controller is disabled and mu, cr stay at their initial values),
      "joint" (original behaviour), "mutation_only", "crossover_only".
      All modes share identical representation, operators, repair,
      elitism, seeds, and evaluation budget, so GA-only vs GA-RL is a
      matched comparison.
  A2. Multi-seed batch runner with per-instance, per-seed CSV rows.
  A3. Optional relative-gap computation against a reference-optima CSV
      (columns: instance, reference_makespan).
  A4. Paired summary + Wilcoxon signed-rank test between two result
      CSVs (requires scipy; degrades gracefully without it).
  A5. Plotting is OFF by default in batch mode (`make_plots=False`);
      the original per-instance network/Gantt plots are now opt-in.

Dependencies: numpy, pandas, matplotlib (plots only),
              networkx (network plot only), scipy (stats only, optional).
"""

import os
import time
import copy
import random
import argparse
import statistics
from collections import defaultdict, deque
from itertools import combinations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Defaults (kept identical to the original experimental configuration)
# ---------------------------------------------------------------------------
DEFAULT_POP_SIZE = 40
DEFAULT_GENERATIONS = 100
DEFAULT_RL_INTERVAL = 5
DEFAULT_SEEDS = [42]

MU_INIT, CR_INIT = 0.12, 0.80
MU_MIN, MU_MAX = 0.01, 0.30
CR_MIN, CR_MAX = 0.50, 1.00
ELITE_COUNT = 2
TOURNAMENT_K = 3
Q_ALPHA, Q_GAMMA, Q_EPSILON = 0.3, 0.9, 0.3
DIV_CHANGE_EPS = 0.02


# ---------------------------------------------------------------------------
# 1) Parser for the compact .rcp / .RCP format (PSPLIB-style)
# ---------------------------------------------------------------------------
def parse_compact_rcp(filename):
    with open(filename, "r") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

    num_jobs, num_resources = map(int, lines[0].split())
    capacities = list(map(int, lines[1].split()))
    if len(capacities) != num_resources:
        raise ValueError(
            f"Expected {num_resources} capacities, found {len(capacities)}"
        )

    jobs, job_id = {}, 1
    for line in lines[2:]:
        values = list(map(int, line.split()))
        if len(values) < 1 + num_resources + 1:
            raise ValueError(f"Malformed job line for job {job_id}: {line}")
        duration = values[0]
        resources = values[1:1 + num_resources]
        num_succ = values[1 + num_resources]
        successors = values[2 + num_resources: 2 + num_resources + num_succ]
        jobs[job_id] = {"duration": duration,
                        "resources": resources,
                        "successors": successors}
        job_id += 1

    predecessors = {i: [] for i in range(1, num_jobs + 1)}
    for i, info in jobs.items():
        for succ in info["successors"]:
            if 1 <= succ <= num_jobs:
                predecessors[succ].append(i)

    return {"num_jobs": num_jobs, "num_resources": num_resources,
            "capacities": capacities, "jobs": jobs,
            "predecessors": predecessors}


# ---------------------------------------------------------------------------
# 2) SSGS decoder (unchanged)
# ---------------------------------------------------------------------------
def ssgs_from_permutation(problem, permutation, capacities_override=None):
    """Serial schedule generation scheme; permutation acts as priority list."""
    jobs = problem["jobs"]
    preds = problem["predecessors"]
    R = problem["num_resources"]
    horizon = sum(j["duration"] for j in jobs.values()) + 5

    caps = (capacities_override[:] if capacities_override is not None
            else problem.get("capacities"))
    if caps is None:
        caps = [max(jobs[j]["resources"][r] for j in jobs)
                * max(1, len(jobs) // 4) for r in range(R)]
        caps = [max(1, c) for c in caps]

    res_profile = [caps[:] for _ in range(horizon)]
    start_times, finish_times = {}, {}
    unscheduled = list(permutation)

    def all_preds_scheduled(j):
        return all(p in finish_times for p in preds.get(j, []))

    while unscheduled:
        progressed = False
        for idx, job in enumerate(unscheduled):
            if not all_preds_scheduled(job):
                continue
            progressed = True
            dur = jobs[job]["duration"]
            est = max((finish_times[p] for p in preds.get(job, [])), default=0)

            if dur == 0:
                start_times[job] = finish_times[job] = est
                unscheduled.pop(idx)
                break

            t = est
            while True:
                if t + dur > len(res_profile):
                    res_profile.extend(caps[:] for _ in
                                       range((t + dur) - len(res_profile) + 5))
                feasible = all(
                    jobs[job]["resources"][r] <= res_profile[tt][r]
                    for tt in range(t, t + dur) for r in range(R)
                )
                if feasible:
                    for tt in range(t, t + dur):
                        for r in range(R):
                            res_profile[tt][r] -= jobs[job]["resources"][r]
                    start_times[job] = t
                    finish_times[job] = t + dur
                    break
                t += 1
            unscheduled.pop(idx)
            break

        if not progressed:
            raise RuntimeError("SSGS could not schedule any job — possible "
                               "cycle in predecessors or malformed instance.")

    makespan = max(finish_times.values()) if finish_times else 0
    return {"start_times": start_times, "finish_times": finish_times,
            "makespan": makespan}


# ---------------------------------------------------------------------------
# 3) Precedence repair (unchanged)
# ---------------------------------------------------------------------------
def repair_permutation_to_precedence(permutation, problem):
    """Order-preserving topological repair: among eligible activities,
    always pick the one appearing earliest in the input permutation."""
    preds = {j: set(problem["predecessors"].get(j, [])) for j in permutation}
    for j in permutation:
        for s in problem["jobs"][j]["successors"]:
            if s in preds:
                preds[s].add(j)
    indeg = {j: len(preds[j]) for j in permutation}
    perm_pos = {v: i for i, v in enumerate(permutation)}
    readyq = deque(sorted((j for j in permutation if indeg[j] == 0),
                          key=lambda x: perm_pos[x]))
    out, used = [], set()
    while readyq:
        cur = readyq.popleft()
        if cur in used:
            continue
        out.append(cur)
        used.add(cur)
        for s in problem["jobs"][cur]["successors"]:
            if s not in indeg:
                continue
            indeg[s] -= 1
            if indeg[s] == 0:
                inserted = False
                for i in range(len(readyq)):
                    if perm_pos[readyq[i]] > perm_pos[s]:
                        readyq.insert(i, s)
                        inserted = True
                        break
                if not inserted:
                    readyq.append(s)
    if len(out) != len(permutation):
        out.extend(j for j in permutation if j not in used)
    return out


# ---------------------------------------------------------------------------
# 4) GA operators (unchanged)
# ---------------------------------------------------------------------------
def init_population(n_pop, job_list):
    """Uniform random permutations (feasibility restored by repair/SSGS)."""
    pop = []
    for _ in range(n_pop):
        p = job_list[:]
        random.shuffle(p)
        pop.append(p)
    return pop


def order_crossover(p1, p2):
    n = len(p1)
    a, b = sorted(random.sample(range(n), 2))
    child = [-1] * n
    child[a:b + 1] = p1[a:b + 1]
    fill = idx = (b + 1) % n
    while -1 in child:
        if p2[idx] not in child:
            child[fill] = p2[idx]
            fill = (fill + 1) % n
        idx = (idx + 1) % n
    return child


def mutate_swap(individual, mu):
    if random.random() < mu:
        i, j = random.sample(range(len(individual)), 2)
        individual[i], individual[j] = individual[j], individual[i]


def tournament_selection(pop, fitnesses, k=TOURNAMENT_K):
    cand = random.sample(range(len(pop)), k)
    cand.sort(key=lambda i: fitnesses[i])
    return copy.deepcopy(pop[cand[0]])


def avg_pairwise_kendall(pop):
    """Average normalized Kendall-tau distance over all population pairs."""
    if len(pop) < 2:
        return 0.0
    n = len(pop[0])
    total, pairs = 0.0, 0
    for i, j in combinations(range(len(pop)), 2):
        a, b = pop[i], pop[j]
        pos = {v: idx for idx, v in enumerate(a)}
        inv = [pos[x] for x in b]
        inv_count = sum(1 for p in range(n) for q in range(p + 1, n)
                        if inv[p] > inv[q])
        max_inv = n * (n - 1) / 2
        total += inv_count / max_inv if max_inv > 0 else 0.0
        pairs += 1
    return total / pairs


# ---------------------------------------------------------------------------
# 5) Tabular Q-learning controller (unchanged logic)
# ---------------------------------------------------------------------------
class SimpleQLearner:
    def __init__(self, alpha=Q_ALPHA, gamma=Q_GAMMA, epsilon=Q_EPSILON):
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.Q = defaultdict(lambda: np.zeros(3))

    def discretize(self, diversity, div_change, conv_delta, mu, cr):
        d = 0 if diversity < 0.2 else (2 if diversity > 0.6 else 1)

        # YENİ: diversity'nin değişimi
        if div_change > DIV_CHANGE_EPS:
            dc = 2          # increasing 
        elif div_change < -DIV_CHANGE_EPS:
            dc = 0          # decreasing 
        else:
            dc = 1          # stable

        if conv_delta > 1e-6:
            c = 0          # improving
        elif conv_delta < -1e-6:
            c = 2          # worsening
        else:
            c = 1          # stable

        mu_bin = 0 if mu < 0.05 else (2 if mu > 0.2 else 1)
        cr_bin = 0 if cr < 0.5 else (2 if cr > 0.8 else 1)   

        return (d, dc, c, mu_bin, cr_bin)

    def select(self, state):
        if random.random() < self.epsilon:
            return random.randrange(3)
        return int(np.argmax(self.Q[state]))

    def update(self, state, action, reward, next_state):
        q = self.Q[state][action]
        qn = np.max(self.Q[next_state]) if next_state in self.Q else 0.0
        self.Q[state][action] = q + self.alpha * (reward + self.gamma * qn - q)


# ---------------------------------------------------------------------------
# 6) Main GA loop with optional RL control
# ---------------------------------------------------------------------------
def run_ga_with_rl(problem,
                   pop_size=DEFAULT_POP_SIZE,
                   generations=DEFAULT_GENERATIONS,
                   rl_interval=DEFAULT_RL_INTERVAL,
                   control_mode="joint",     # "joint"|"mutation_only"|"crossover_only"|"none"
                   alpha=Q_ALPHA, gamma=Q_GAMMA, epsilon=Q_EPSILON,
                   capacities_override=None,
                   verbose=False):
    
    """One GA (or GA-RL) run on a parsed problem instance.

    control_mode="none" gives the matched static-GA baseline: identical
    machinery, mu and cr frozen at MU_INIT / CR_INIT, no controller calls.
    """

    # ==========================================
    # initial GA parameters
    # ==========================================
    mu, cr = MU_INIT, CR_INIT


    job_ids = list(problem["jobs"].keys())

    pop = init_population(pop_size, job_ids)

    fitnesses = [
        ssgs_from_permutation(
            problem, ind, capacities_override
        )["makespan"]
        for ind in pop
    ]

    initial_best_makespan = min(fitnesses)
    initial_avg_makespan = sum(fitnesses) / len(fitnesses)


    use_rl = control_mode != "none"

    qlearner = (
        SimpleQLearner(alpha, gamma, epsilon)
        if use_rl else None
    )

    # ==========================================
    # historical and best solution info
    # ==========================================
    best_history = []

    best_overall = None
    best_fitness = float("inf")
    best_makespan_gen = 0

    # previous RL state and action
    prev_state = None
    last_action = None

    # previous values on RL decision point
    prev_rl_best = None
    prev_rl_diversity = None

    start_t = time.time()


    mu_history = []
    cr_history = []
    reward_history = []
    div_history = []


    #main loop
    for gen in range(1, generations + 1):

        new_pop = []

        idx_sorted = sorted(
            range(len(pop)),
            key=lambda i: fitnesses[i]
        )

        for i in idx_sorted[:ELITE_COUNT]:
            new_pop.append(copy.deepcopy(pop[i]))

        while len(new_pop) < pop_size:

            p1 = tournament_selection(pop, fitnesses)
            p2 = tournament_selection(pop, fitnesses)

            # CROSSOVER
            if random.random() < cr:
                child = order_crossover(p1, p2)
            else:
                child = copy.deepcopy(p1)

            # PRECEDENCE REPAIR
            child = repair_permutation_to_precedence(
                child,
                problem
            )

            # MUTATION
            mutate_swap(child, mu)

            # PRECEDENCE REPAIR
            child = repair_permutation_to_precedence(
                child,
                problem
            )

            new_pop.append(child)

        pop = new_pop

        fitnesses = [
            ssgs_from_permutation(
                problem,
                ind,
                capacities_override
            )["makespan"]
            for ind in pop
        ]


        gen_best_idx = int(np.argmin(fitnesses))

        gen_best = fitnesses[gen_best_idx]


        if gen_best < best_fitness:

            best_fitness = gen_best

            best_overall = copy.deepcopy(
                pop[gen_best_idx]
            )

            best_makespan_gen = gen

        # Best-so-far history
        best_history.append(best_fitness)


        if use_rl and (gen % rl_interval) == 0:

            diversity = avg_pairwise_kendall(pop)

            # change between two RL point
            if prev_rl_best is None:

                # First RL decision point
                # İt cant measure effect of RL.
                improvement = 0
                conv_delta = 0
                div_change = 0

            else:

                # makespan improvement gather from previous RL point.
                improvement = max(
                    0,
                    (prev_rl_best - best_fitness)/prev_rl_best
                )

                conv_delta = (
                    prev_rl_best - best_fitness
                )

                # Diversity change
                div_change = (
                    diversity - prev_rl_diversity
                )


            state = qlearner.discretize(
                diversity,
                div_change,
                conv_delta,
                mu,
                cr
            )

            # update qtable as effect of previous RL
            if prev_state is not None:

                reward = (
                    0.5 * improvement
                    +
                    0.5 * div_change
                )

                qlearner.update(
                    prev_state,
                    last_action,
                    reward,
                    state
                )

            else:

                reward = 0

            # choose action
            action = qlearner.select(state)

            old_mu, old_cr = mu, cr


            # ACTION 0 -> DECREASE
            if action == 0:

                if control_mode in (
                    "joint",
                    "mutation_only"
                ):
                    mu = max(
                        MU_MIN,
                        mu * 0.55
                    )

                if control_mode in (
                    "joint",
                    "crossover_only"
                ):
                    cr = max(
                        CR_MIN,
                        cr - 0.05
                    )

            # ACTION 2 -> INCREASE
            elif action == 2:

                if control_mode in (
                    "joint",
                    "mutation_only"
                ):
                    mu = min(
                        MU_MAX,
                        mu * 1.5
                    )

                if control_mode in (
                    "joint",
                    "crossover_only"
                ):
                    cr = min(
                        CR_MAX,
                        cr + 0.05
                    )

            # ACTION 1 -> KEEP


            if prev_state is not None:

                if reward <= 0:

                    qlearner.epsilon = min(
                        0.9,
                        qlearner.epsilon + 0.05
                    )

                else:

                    qlearner.epsilon = max(
                        0.2,
                        qlearner.epsilon * 0.98
                    )

            # keep values for next RL decision
            prev_state = state
            last_action = action

            prev_rl_best = best_fitness
            prev_rl_diversity = diversity


            mu_history.append(mu)
            cr_history.append(cr)
            reward_history.append(reward)
            div_history.append(diversity)


            if verbose:

                print(
                    f"[RL] Gen {gen}: "
                    f"state={state}, "
                    f"action={['dec', 'keep', 'inc'][action]}, "
                    f"improvement={improvement:.3f}, "
                    f"conv_delta={conv_delta:.3f}, "
                    f"div_change={div_change:.3f}, "
                    f"reward={reward:.3f}, "
                    f"mu {old_mu:.4f}->{mu:.4f}, "
                    f"cr {old_cr:.2f}->{cr:.2f}, "
                    f"eps={qlearner.epsilon:.3f}, "
                    f"div={diversity:.3f}"
                )



        if verbose and (
            gen % max(1, generations // 8) == 0
            or gen <= 6
        ):

            print(
                f"Gen {gen}/{generations} | "
                f"best={best_fitness} | "
                f"gen_best={gen_best} | "
                f"mu={mu:.4f} cr={cr:.2f} | "
                f"elapsed={time.time() - start_t:.1f}s"
            )

    final_schedule = ssgs_from_permutation(
        problem,
        best_overall,
        capacities_override
    )


    return {
        "best_perm": best_overall,
        "best_makespan": final_schedule["makespan"],
        "initial_best_makespan": initial_best_makespan,
        "initial_avg_makespan": initial_avg_makespan,
        "start_times": final_schedule["start_times"],
        "history": best_history,
        "mu_list": mu_history,
        "cr_list": cr_history,
        "reward_list": reward_history,
        "div_list": div_history,
        "best_makespan_gen": best_makespan_gen,
        "control_mode": control_mode
    }


"""
def run_ga_with_rl(problem,
                   pop_size=DEFAULT_POP_SIZE,
                   generations=DEFAULT_GENERATIONS,
                   rl_interval=DEFAULT_RL_INTERVAL,
                   control_mode="joint",     # "joint"|"mutation_only"|"crossover_only"|"none"
                   alpha=Q_ALPHA, gamma=Q_GAMMA, epsilon=Q_EPSILON,
                   capacities_override=None,
                   verbose=False):
  #  One GA (or GA-RL) run on a parsed problem instance.

  #  control_mode="none" gives the matched static-GA baseline: identical
  #  machinery, mu and cr frozen at MU_INIT / CR_INIT, no controller calls.
    
    mu, cr = MU_INIT, CR_INIT

    job_ids = list(problem["jobs"].keys())
    pop = init_population(pop_size, job_ids)
    fitnesses = [ssgs_from_permutation(problem, ind, capacities_override)["makespan"]
                 for ind in pop]

    initial_best_makespan = min(fitnesses)
    initial_avg_makespan = sum(fitnesses) / len(fitnesses)

    use_rl = control_mode != "none"
    qlearner = SimpleQLearner(alpha, gamma, epsilon) if use_rl else None

    best_history = []
    best_overall, best_fitness = None, float("inf")
    best_makespan_gen = 0
    prev_state = last_action = None
    prev_diversity = None                      # F2: local, not a fn attribute
    start_t = time.time()

    mu_history, cr_history, reward_history, div_history = [], [], [], []

    for gen in range(1, generations + 1):
        new_pop = []
        idx_sorted = sorted(range(len(pop)), key=lambda i: fitnesses[i])
        for i in idx_sorted[:ELITE_COUNT]:
            new_pop.append(copy.deepcopy(pop[i]))

        while len(new_pop) < pop_size:
            p1 = tournament_selection(pop, fitnesses)
            p2 = tournament_selection(pop, fitnesses)
            if random.random() < cr:
                child = order_crossover(p1, p2)
            else:
                child = copy.deepcopy(p1)
            child = repair_permutation_to_precedence(child, problem)
            mutate_swap(child, mu)
            child = repair_permutation_to_precedence(child, problem)
            new_pop.append(child)

        pop = new_pop
        fitnesses = [ssgs_from_permutation(problem, ind, capacities_override)["makespan"]
                     for ind in pop]

        gen_best_idx = int(np.argmin(fitnesses))
        gen_best = fitnesses[gen_best_idx]
        if gen_best < best_fitness:
            best_fitness = gen_best
            best_overall = copy.deepcopy(pop[gen_best_idx])
            best_makespan_gen = gen
        best_history.append(best_fitness)

        # ----- RL decision step (F1: uses the rl_interval PARAMETER) -----
        if use_rl and (gen % rl_interval) == 0:
            diversity = avg_pairwise_kendall(pop)
            conv_delta = (best_history[-2] - best_history[-1]
                          if len(best_history) >= 2 else 0)
            state = qlearner.discretize(diversity, conv_delta, mu)
            action = qlearner.select(state)
            old_mu, old_cr = mu, cr

            if action == 0:      # decrease
                if control_mode in ("joint", "mutation_only"):
                    mu = max(MU_MIN, mu * 0.55)
                if control_mode in ("joint", "crossover_only"):
                    cr = max(CR_MIN, cr - 0.05)
            elif action == 2:    # increase
                if control_mode in ("joint", "mutation_only"):
                    mu = min(MU_MAX, mu * 1.5)
                if control_mode in ("joint", "crossover_only"):
                    cr = min(CR_MAX, cr + 0.05)
            # action == 1 -> keep

            improvement = (max(0, best_history[-2] - best_history[-1])
                           if len(best_history) >= 2 else 0)
            if prev_diversity is None:
                prev_diversity = diversity
            div_change = diversity - prev_diversity
            prev_diversity = diversity
            reward = 0.8 * improvement + 0.2 * div_change

            if prev_state is not None:
                qlearner.update(prev_state, last_action, reward, state)
            prev_state, last_action = state, action

            if reward == 0:
                qlearner.epsilon = min(0.9, qlearner.epsilon + 0.05)
            else:
                qlearner.epsilon = max(0.2, qlearner.epsilon * 0.98)

            if verbose:
                print(f"[RL] Gen {gen}: state={state}, "
                      f"action={['dec', 'keep', 'inc'][action]}, "
                      f"mu {old_mu:.4f}->{mu:.4f}, cr {old_cr:.2f}->{cr:.2f}, "
                      f"reward={reward:.3f}, eps={qlearner.epsilon:.3f}, "
                      f"div={diversity:.3f}")

            mu_history.append(mu)
            cr_history.append(cr)
            reward_history.append(reward)
            div_history.append(diversity)

        if verbose and (gen % max(1, generations // 8) == 0 or gen <= 6):
            print(f"Gen {gen}/{generations} | best={best_fitness} | "
                  f"gen_best={gen_best} | mu={mu:.4f} cr={cr:.2f} | "
                  f"elapsed={time.time() - start_t:.1f}s")

    final_schedule = ssgs_from_permutation(problem, best_overall,
                                           capacities_override)
    return {"best_perm": best_overall,
            "best_makespan": final_schedule["makespan"],
            "initial_best_makespan": initial_best_makespan,
            "initial_avg_makespan": initial_avg_makespan,
            "start_times": final_schedule["start_times"],
            "history": best_history,
            "mu_list": mu_history, "cr_list": cr_history,
            "reward_list": reward_history, "div_list": div_history,
            "best_makespan_gen": best_makespan_gen,
            "control_mode": control_mode}
"""

# ---------------------------------------------------------------------------
# 7) Batch experiments: folder x seeds x control modes
# ---------------------------------------------------------------------------
def run_folder_experiments(folder_path,
                           pop_size=DEFAULT_POP_SIZE,
                           generations=DEFAULT_GENERATIONS,
                           rl_interval=DEFAULT_RL_INTERVAL,
                           seeds=DEFAULT_SEEDS,
                           control_mode="joint",
                           reference_csv=None,   # A3: instance,reference_makespan
                           make_plots=False,     # A5: off in batch mode
                           verbose=False):
    reference = {}
    if reference_csv and os.path.exists(reference_csv):
        ref_df = pd.read_csv(reference_csv)
        reference = dict(zip(ref_df["instance"].astype(str),
                             ref_df["reference_makespan"]))

    files = sorted(f for f in os.listdir(folder_path)
                   if f.lower().endswith(".rcp"))
    print(f"Found {len(files)} RCPSP instances in {folder_path} "
          f"(mode={control_mode}, seeds={seeds})")

    results = []
    for fname in files:
        problem = parse_compact_rcp(os.path.join(folder_path, fname))
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            start = time.time()
            res = run_ga_with_rl(problem, pop_size=pop_size,
                                 generations=generations,
                                 rl_interval=rl_interval,
                                 control_mode=control_mode,
                                 verbose=verbose)
            runtime = time.time() - start

            row = {"instance": fname, "seed": seed,
                   "control_mode": control_mode,
                   "jobs": problem["num_jobs"],
                   "resources": problem["num_resources"],
                   "initial_makespan": res["initial_best_makespan"],
                   "initial_avg_makespan": res["initial_avg_makespan"],
                   "best_makespan": res["best_makespan"],
                   "improvement": (res["initial_best_makespan"]
                                   - res["best_makespan"]),
                   "runtime_sec": round(runtime, 2),
                   "final_mu": res["mu_list"][-1] if res["mu_list"] else MU_INIT,
                   "final_cr": res["cr_list"][-1] if res["cr_list"] else CR_INIT,
                   "avg_diversity": (float(np.mean(res["div_list"]))
                                     if res["div_list"] else None),
                   "best_makespan_gen": res["best_makespan_gen"]}

            key = os.path.splitext(fname)[0]
            ref = reference.get(fname, reference.get(key))
            if ref is not None and ref > 0:
                row["reference_makespan"] = ref
                row["relative_gap_pct"] = round(
                    100.0 * (res["best_makespan"] - ref) / ref, 4)
                row["reference_hit"] = int(res["best_makespan"] <= ref)

            results.append(row)

            if make_plots:
                schedule = ssgs_from_permutation(problem, res["best_perm"])
                plot_gantt_chart(schedule)

    df = pd.DataFrame(results)
    out = (f"results_{os.path.basename(os.path.normpath(folder_path))}"
           f"_{control_mode}_g{generations}_p{pop_size}"
           f"_s{'-'.join(map(str, seeds))}.csv")          # F4
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows -> {out}")
    return df, out


def run_many_seeds(filename, seeds=(42, 99, 123, 7, 2025), **kwargs):
    """Repeated independent runs of a single instance (supported multi-seed
    entry point; replaces the broken run_multiple_tests). F3."""
    prob = parse_compact_rcp(filename)
    makespans = []
    for s in seeds:
        random.seed(s)
        np.random.seed(s)
        res = run_ga_with_rl(prob, **kwargs)
        makespans.append(res["best_makespan"])
        print(f"seed={s} -> best_makespan={res['best_makespan']}")
    avg = statistics.mean(makespans)
    std = statistics.stdev(makespans) if len(makespans) > 1 else 0.0
    print(f"seeds={list(seeds)} makespans={makespans} "
          f"avg={avg:.2f} std={std:.2f}")
    return makespans, avg, std


# ---------------------------------------------------------------------------
# 8) Paired comparison between two result CSVs (e.g. GA-only vs GA-RL)  A4
# ---------------------------------------------------------------------------
def paired_comparison(csv_a, csv_b, label_a="GA", label_b="GA-RL"):
    a = pd.read_csv(csv_a)
    b = pd.read_csv(csv_b)
    merged = a.merge(b, on=["instance", "seed"], suffixes=("_a", "_b"))
    if merged.empty:
        raise ValueError("No (instance, seed) pairs shared between the CSVs.")

    diff = merged["best_makespan_a"] - merged["best_makespan_b"]
    summary = {
        "pairs": len(merged),
        f"mean_makespan_{label_a}": merged["best_makespan_a"].mean(),
        f"mean_makespan_{label_b}": merged["best_makespan_b"].mean(),
        "mean_diff (a-b)": diff.mean(),
        f"{label_b}_wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        f"{label_a}_wins": int((diff < 0).sum()),
    }
    try:
        from scipy.stats import wilcoxon
        nz = diff[diff != 0]
        if len(nz) >= 10:
            stat, p = wilcoxon(nz)
            summary["wilcoxon_stat"] = float(stat)
            summary["wilcoxon_p"] = float(p)
            # matched-pairs rank-biserial effect size
            summary["rank_biserial_r"] = float(
                1 - 2 * stat / (len(nz) * (len(nz) + 1) / 2))
        else:
            summary["wilcoxon_p"] = None
    except ImportError:
        summary["wilcoxon_p"] = "scipy not installed"

    for k, v in summary.items():
        print(f"{k}: {v}")
    return summary


# ---------------------------------------------------------------------------
# 9) Plotting utilities (opt-in; unchanged behaviour)
# ---------------------------------------------------------------------------
def plot_gantt_chart(schedule, save_path=None):
    import matplotlib.pyplot as plt
    st, ft = schedule["start_times"], schedule["finish_times"]
    jobs = sorted(st, key=lambda j: st[j])
    plt.figure(figsize=(14, 6))
    for j in jobs:
        plt.barh(y=j, width=ft[j] - st[j], left=st[j])
        plt.text(st[j] + (ft[j] - st[j]) / 2, j, str(j),
                 va="center", ha="center", fontsize=7)
    plt.xlabel("Time"); plt.ylabel("Jobs")
    plt.title("Gantt Chart (Start-Finish Schedule)"); plt.grid()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    else:
        plt.show()


def plot_rl_dynamics(result, rl_interval=DEFAULT_RL_INTERVAL, save_path=None):
    import matplotlib.pyplot as plt
    if not result.get("mu_list"):
        print("No RL data to plot (control_mode may be 'none').")
        return
    gens = np.arange(1, len(result["mu_list"]) + 1) * rl_interval
    plt.figure(figsize=(12, 8))
    panels = [("mu_list", "Mutation Rate (mu)", "orange"),
              ("cr_list", "Crossover Rate (cr)", "blue"),
              ("reward_list", "Reward", "green"),
              ("div_list", "Population Diversity", "red")]
    for i, (key, title, color) in enumerate(panels, 1):
        plt.subplot(2, 2, i)
        plt.plot(gens, result[key], color=color)
        plt.title(title); plt.xlabel("Generation"); plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    else:
        plt.show()


# ---------------------------------------------------------------------------
# 10) Command-line entry point
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="GA-RL RCPSP experiments")
    ap.add_argument("folder", help="folder containing .rcp/.RCP instances")
    ap.add_argument("--mode", default="joint",
                    choices=["joint", "mutation_only", "crossover_only",
                             "none"],
                    help="'none' = matched static-GA baseline")
    ap.add_argument("--pop", type=int, default=DEFAULT_POP_SIZE)
    ap.add_argument("--gens", type=int, default=DEFAULT_GENERATIONS)
    ap.add_argument("--rl-interval", type=int, default=DEFAULT_RL_INTERVAL)
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--reference-csv", default=None,
                    help="CSV with columns: instance, reference_makespan")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    run_folder_experiments(args.folder, pop_size=args.pop,
                           generations=args.gens,
                           rl_interval=args.rl_interval,
                           seeds=args.seeds, control_mode=args.mode,
                           reference_csv=args.reference_csv,
                           make_plots=args.plots, verbose=args.verbose)


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# Typical experimental campaign (matches the revised manuscript):
#
#   # GA-RL, three seeds, full benchmark set
#   python ga_rl_rcpsp.py j30_ins --mode joint --seeds 42 99 123 \
#          --gens 100 --reference-csv j30_opt.csv
#
#   # Matched static-GA baseline (identical everything, RL disabled)
#   python ga_rl_rcpsp.py j30_ins --mode none  --seeds 42 99 123 \
#          --gens 100 --reference-csv j30_opt.csv
#
#   # Ablations
#   python ga_rl_rcpsp.py j30_ins --mode mutation_only  --seeds 42 99 123
#   python ga_rl_rcpsp.py j30_ins --mode crossover_only --seeds 42 99 123
#
#   # Paired statistics
#   >>> from ga_rl_rcpsp import paired_comparison
#   >>> paired_comparison("results_j30_ins_none_...csv",
#   ...                   "results_j30_ins_joint_...csv")
# ---------------------------------------------------------------------------

