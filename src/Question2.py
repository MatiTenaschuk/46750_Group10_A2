"""Question 2: the pricing problem M^DP, the three requirements one at a time, and the sensitivity to the cap.

    python main.py q2 --time-limit 600                     # base case
    python main.py q2 --sensitivity --time-limit 300       # sweep of the cap factor f
    python main.py q2 --plot-only                          # Figures
    python main.py q2 --loose-cap 2 3 4 5 6 8              # model C alone at loose caps: where the cap stops binding

--------------------------------------------
M^DP = M^C  +  posted prices x_t  +  every member's KKT conditions.
    * Everything M^C already has (members' variables and constraints, connection point, cap, objective) is built by
      the parent class CommunityModel (Question 1).
    * IR benchmark (ir_benchmark): each member's cost under its own individual contract.

Notation: report <-> code
    x_t, x_{i,t}                self.x[t], self.x[i, t]  (self.price(i, t))
    l, d+, d-, pv               v["load"], v["dev_pos"], v["dev_neg"], v["pv"]        (v = self.member_vars[i])
    p^ch, p^dis, e              v["charge"], v["discharge"], v["soc"]
    n_{i,t} (net consumption)   self.net[i][t]
    lambda, eta, omega, mu, psi, zeta, sigma, nu, upsilon, xi, phi    self.duals[i]["lam"], ["theta"], ...
    D_i, B_i, w_i               self.dual_obj[i], benchmark[i], self.w[i]
"""
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandas as pd

from src.Question1 import CommunityModel, add_member, with_cap_factor, break_even


class PricingModel(CommunityModel):
    """M^DP: the manager posts one price x_t per hour (the same for every member) and every member reacts optimally.

    method   : 'bigM' -> every pair 0 <= a, b >= 0 becomes  a <= M_P u,  b <= M_D (1 - u),  u binary
               'SOS1' -> {a, b} is a special ordered set of type 1 (no M to choose)
    x_max    : price bound 0 <= x_t <= x_max. Default: max_t p_t + (1-beta) tau^imp + alpha, the
               highest internal price M^C can ever have (cap multiplier gamma_t <= alpha), so M^C's prices are allowed.
    M_dual   : M_D, one constant for all multipliers (DKK/kWh). M_P is computed per pair from the data.
    """

    def __init__(self, com, method="bigM", x_max=None, M_dual=None, time_limit=600, mip_gap=1e-4,
                 budget_balance=False, benchmark=None, soft_ir=False, discriminate=False, name="DP", verbose=False):
        """budget_balance : True -> the manager collects exactly what it pays the DSO over the day
        benchmark      : {member: cost alone} -> individual rationality: no member pays more than alone
        soft_ir        : True -> a member may pay more than alone, by w_i >= 0. Used when the hard version is
                         infeasible: the members with w_i > 0 are the ones that block, and w_i is how much they would
                         have to be given. Solved lexicographically, in two stages: (1) minimize sum_i w_i alone; its
                         best bound certifies whether IR can be met at all (bound > 0: proven impossible); (2) keep
                         sum_i w_i at that value and minimize the community cost.
        discriminate   : True -> one price x_{i,t} per member and hour instead of one x_t for everybody (per-consumer
                         price discrimination). Everything else is unchanged."""
        # M^DP has the connection point of M^C: one meter, the community cap, the discounted tariffs
        super().__init__(com, meter="community", use_cap=True, use_discount=True, name=name, verbose=verbose)
        if method not in ("bigM", "SOS1"):
            raise ValueError("method must be 'bigM' or 'SOS1'")
        self.method = method
        contract = com.contract
        if x_max is None:
            x_max = (max(com.energy_price) + (1 - contract.tariff_discount_ratio) * com.import_tariff
                     + contract.penalty_DKK_per_kWh)
        self.x_max = float(x_max)
        # Multipliers are bounded by a few times the price bound: psi <= 2 c^L, zeta <= x_max, mu and omega
        # <= x_max + 2 c^L, sigma (value of stored energy) <= x_max / eta, xi and phi by differences of sigma.
        self.M_dual = float(M_dual) if M_dual is not None else 4 * self.x_max
        self.time_limit, self.mip_gap = time_limit, mip_gap
        self.budget_balance, self.benchmark = budget_balance, benchmark
        self.soft_ir = soft_ir
        self.discriminate = discriminate

    def build(self):
        super().build()          # M^C: members, connection point, cap, internal balance, objective
        m, T = self.m, self.T

        # --- Upper level: the posted prices (report 2.1.4): the same for every member, or one per member -----------
        if self.discriminate:
            self.x = m.addVars(self.ids, T, lb=0, ub=self.x_max, name="x")     # x_{i,t}
        else:
            self.x = m.addVars(T, lb=0, ub=self.x_max, name="x")               # x_t

        # --- Lower level: every member's KKT conditions  ---------------------------------------------
        self.duals, self.pairs = {}, []
        for d in self.com.members:
            self._add_member_kkt(d)

        # --- Complementarity, linearized  ------------------------------------------------------------
        self._add_complementarity()

        # --- Budget balance and individual rationality, linear thanks to strong duality --------------
        self._add_requirements()

        # The objective is NOT changed: it is M^C's . The prices x_t are not in it, the members'
        # payments x_t q_{i,t} are transfers in the community. x_t acts only through x_t - lambda = 0.
        m.update()
        return self
    def price(self, i, t):
        """The price member i sees in hour t: x_t (uniform) or x_{i,t} (discrimination)."""
        return self.x[i, t] if self.discriminate else self.x[t]

    def _add_member_kkt(self, d):
        """Multipliers, stationarity and the list of complementarity pairs of one member."""
        m, T, i = self.m, self.T, d.consumer_id
        v = self.member_vars[i]
        last = T[-1]
        D = {}   # this member's multipliers

        # ---- multipliers: free for equalities, >= 0 for inequalities (dual feasibility) -------------------------
        D["lam"] = m.addVars(T, lb=-GRB.INFINITY, name=f"{i}_lambda")     # balance q = l + p^ch - pv - p^dis
        D["theta"] = m.addVars(T, lb=-GRB.INFINITY, name=f"{i}_theta")    # deviation link l - l^ref - d+ + d- = 0
        D["om_up"] = m.addVars(T, lb=0, name=f"{i}_omega_up")             # l <= L^max
        D["om_lo"] = m.addVars(T, lb=0, name=f"{i}_omega_lo")             # l >= L^min
        D["psi_p"] = m.addVars(T, lb=0, name=f"{i}_psi_plus")             # d+ >= 0
        D["psi_m"] = m.addVars(T, lb=0, name=f"{i}_psi_minus")            # d- >= 0
        D["mu"] = m.addVar(lb=0, name=f"{i}_mu")                          # daily minimum
        if d.has_pv:
            D["z_up"] = m.addVars(T, lb=0, name=f"{i}_zeta_up")           # pv <= PV^max   (zeta, not rho!!!)
            D["z_lo"] = m.addVars(T, lb=0, name=f"{i}_zeta_lo")           # pv >= 0
        if d.has_battery:
            D["sig"] = m.addVars(T, lb=-GRB.INFINITY, name=f"{i}_sigma")  # state-of-charge dynamics
            D["nu_up"] = m.addVars(T, lb=0, name=f"{i}_nu_up")            # p^ch <= P^ch
            D["nu_lo"] = m.addVars(T, lb=0, name=f"{i}_nu_lo")            # p^ch >= 0
            D["ups_up"] = m.addVars(T, lb=0, name=f"{i}_ups_up")          # p^dis <= P^dis
            D["ups_lo"] = m.addVars(T, lb=0, name=f"{i}_ups_lo")          # p^dis >= 0
            D["xi_up"] = m.addVars(T, lb=0, name=f"{i}_xi_up")            # e <= E  (xi, not kappa, kappa = cap shares)
            D["xi_lo"] = m.addVars(T, lb=0, name=f"{i}_xi_lo")            # e >= 0
            D["phi"] = m.addVar(lb=0, name=f"{i}_phi")                    # end of day e_23 >= E_0
        self.duals[i] = D

        # ---- stationarity: one condition per variable, add up the numbers in front of it  -------------
        cL = d.linear_disutility
        for t in T:
            m.addConstr(self.price(i, t) - D["lam"][t] == 0, name=f"{i}_stat_q[{t}]")       # THE change from A1
            m.addConstr(cL - D["theta"][t] - D["psi_p"][t] == 0, name=f"{i}_stat_dplus[{t}]")
            m.addConstr(cL + D["theta"][t] - D["psi_m"][t] == 0, name=f"{i}_stat_dminus[{t}]")
            m.addConstr(D["lam"][t] + D["theta"][t] - D["mu"] + D["om_up"][t] - D["om_lo"][t] == 0,
                        name=f"{i}_stat_l[{t}]")
            if d.has_pv and d.pv_available[t] > 0:
                m.addConstr(d.pv_marginal_cost - D["lam"][t] + D["z_up"][t] - D["z_lo"][t] == 0,
                            name=f"{i}_stat_pv[{t}]")
            # When PV^max_t = 0 (no PV system, or night), 0 <= pv <= 0 fixes pv at 0: it is not a decision, so it gets
            # no condition. Keeping it would make both pv limits binding with only zeta_up - zeta_lo determined
            # the two multipliers could then grow without limit and always hit M_D.
            if d.has_battery:
                eta_ch, eta_dis = d.battery_charging_efficiency, d.battery_discharging_efficiency
                m.addConstr(D["lam"][t] - eta_ch * D["sig"][t] + D["nu_up"][t] - D["nu_lo"][t] == 0,
                            name=f"{i}_stat_ch[{t}]")
                m.addConstr(-D["lam"][t] + D["sig"][t] / eta_dis + D["ups_up"][t] - D["ups_lo"][t] == 0,
                            name=f"{i}_stat_dis[{t}]")
                if t < last:
                    m.addConstr(D["sig"][t] - D["sig"][t + 1] + D["xi_up"][t] - D["xi_lo"][t] == 0,
                                name=f"{i}_stat_e[{t}]")
                else:
                    m.addConstr(D["sig"][t] + D["xi_up"][t] - D["xi_lo"][t] - D["phi"] == 0,
                                name=f"{i}_stat_e[{t}]")

        # ---- complementarity pairs (a, b, M_P), either the constraint is binding (a = 0) or its multiplier is 0 --
        # M_P is the largest value a can take, from the data, times 1.5 (a bit above the true
        # maximum, so that a binding big-M constraint in validate_dp really means M too small).
        def M(slack_max):
            return 1.5 * float(slack_max) + 1e-3

        P = self.pairs
        for t in T:
            rng = d.load_upper_kWh[t] - d.load_lower_kWh[t]
            P.append((f"{i}: L^max-l [{t}]", d.load_upper_kWh[t] - v["load"][t], D["om_up"][t], M(rng)))
            P.append((f"{i}: l-L^min [{t}]", v["load"][t] - d.load_lower_kWh[t], D["om_lo"][t], M(rng)))
            P.append((f"{i}: d+ [{t}]", v["dev_pos"][t], D["psi_p"][t], M(d.load_upper_kWh[t] - d.reference_load[t])))
            P.append((f"{i}: d- [{t}]", v["dev_neg"][t], D["psi_m"][t], M(d.reference_load[t] - d.load_lower_kWh[t])))
            if d.has_pv and d.pv_available[t] > 0:
                P.append((f"{i}: PV^max-pv [{t}]", d.pv_available[t] - v["pv"][t], D["z_up"][t], M(d.pv_available[t])))
                P.append((f"{i}: pv [{t}]", v["pv"][t], D["z_lo"][t], M(d.pv_available[t])))
            if d.has_battery:
                P.append((f"{i}: P^ch-p^ch [{t}]", d.battery_max_charge_kW - v["charge"][t], D["nu_up"][t],
                          M(d.battery_max_charge_kW)))
                P.append((f"{i}: p^ch [{t}]", v["charge"][t], D["nu_lo"][t], M(d.battery_max_charge_kW)))
                P.append((f"{i}: P^dis-p^dis [{t}]", d.battery_max_discharge_kW - v["discharge"][t], D["ups_up"][t],
                          M(d.battery_max_discharge_kW)))
                P.append((f"{i}: p^dis [{t}]", v["discharge"][t], D["ups_lo"][t], M(d.battery_max_discharge_kW)))
                P.append((f"{i}: E-e [{t}]", d.battery_capacity_kWh - v["soc"][t], D["xi_up"][t],
                          M(d.battery_capacity_kWh)))
                P.append((f"{i}: e [{t}]", v["soc"][t], D["xi_lo"][t], M(d.battery_capacity_kWh)))
        # daily pairs (counted once, not per hour)
        P.append((f"{i}: sum l - E^min", gp.quicksum(v["load"][t] for t in T) - d.min_daily_energy_kWh, D["mu"],
                  M(sum(d.load_upper_kWh) - d.min_daily_energy_kWh)))
        if d.has_battery:
            P.append((f"{i}: e_23 - E_0", v["soc"][last] - d.battery_initial_soc_kWh, D["phi"],
                      M(d.battery_capacity_kWh - d.battery_initial_soc_kWh)))

    def _add_complementarity(self):
        """Big-M (Fortuny-Amat) or SOS1 for every pair, as in the PriceMakerMPEC."""
        m = self.m
        self.u = {}
        for name, a, b, M_P in self.pairs:
            if self.method == "bigM":
                u = self.u[name] = m.addVar(vtype=GRB.BINARY, name=f"u[{name}]")
                m.addConstr(a <= M_P * u)                    # u = 0 -> a = 0: the constraint is binding
                m.addConstr(b <= self.M_dual * (1 - u))      # u = 1 -> b = 0: its multiplier is zero
            else:
                s = m.addVar(lb=0, name=f"s[{name}]")        # SOS1 members must be variables: slack s = a
                m.addConstr(s == a)
                m.addSOS(GRB.SOS_TYPE1, [s, b])

    def _dual_objective(self, d):
        """Member d's total cost written as its DUAL objective (strong duality): what is left of the
        Lagrangian once the stationarity conditions have cancelled every variable, i.e. every
        multiplier times a number from the data. Linear, unlike payment + own cost, which contains x_t q_{i,t}.
            D_i = sum_t [ -theta l^ref - omega_up L^max + omega_lo L^min - zeta_up PV^max
                          - nu_up P^ch - ups_up P^dis - xi_up E ]  + mu E^min  - sigma_0 E_0 + phi E_0
        (the last two come from e_{i,-1} = E_0 in the first SoC equation and from the end-of-day condition)."""
        i, T, D = d.consumer_id, self.T, self.duals[d.consumer_id]
        expr = gp.quicksum(-D["theta"][t] * d.reference_load[t] - D["om_up"][t] * d.load_upper_kWh[t]
                            + D["om_lo"][t] * d.load_lower_kWh[t] for t in T) + D["mu"] * d.min_daily_energy_kWh
        if d.has_pv:
            expr += gp.quicksum(-D["z_up"][t] * d.pv_available[t] for t in T if d.pv_available[t] > 0)
        if d.has_battery:
            expr += gp.quicksum(-D["nu_up"][t] * d.battery_max_charge_kW - D["ups_up"][t] * d.battery_max_discharge_kW
                                - D["xi_up"][t] * d.battery_capacity_kWh for t in T)
            expr += (-D["sig"][T[0]] + D["phi"]) * d.battery_initial_soc_kWh
        return expr

    def _add_requirements(self):
        """Budget balance and individual rationality both over the whole day."""
        m, ids = self.m, self.ids
        self.dual_obj = {d.consumer_id: self._dual_objective(d) for d in self.com.members}
        # what each member pays the manager, sum_t x_t q_{i,t}, without multiplying two variables:
        self.payment_lin = {i: self.dual_obj[i] - self.own_cost[i] for i in ids}
        self.dso_cost = self.cost_meter["community"]          # what the manager pays the DSO (from M^C)
        if self.budget_balance:
            m.addConstr(gp.quicksum(self.payment_lin[i] for i in ids) == self.dso_cost, name="budget_balance")
        self.w = {}
        if self.benchmark is not None:
            for i in ids:
                if self.soft_ir:
                    self.w[i] = m.addVar(lb=0, name=f"w_{i}")   # how much more than alone member i pays
                    m.addConstr(self.dual_obj[i] <= self.benchmark[i] + self.w[i], name=f"IR_{i}")
                else:
                    m.addConstr(self.dual_obj[i] <= self.benchmark[i], name=f"IR_{i}")
        if self.soft_ir:
            m.update()                       # so that getObjective() returns M^C's objective, set in build()
            self.cost_expr = m.getObjective()                  # the community cost (M^C's objective)
            self.w_total = gp.quicksum(self.w.values())
       

    # --- solve -------------------------------------------------------------------------------------------------
    def solve(self):
        if not hasattr(self, "m"):
            self.build()
        self.m.Params.TimeLimit = self.time_limit      # a MILP can take time, stop after time_limit seconds 
        self.m.Params.MIPGap = self.mip_gap            # or when the solution is proven within mip_gap of the best
        lexicographic = self.soft_ir and self.benchmark is not None
        stage1 = {}
        if lexicographic:
            # Stage 1: how little money must the blockers be given, at least? 
            # w_bound > 0 proves that no price satisfies BB + IR (infeasible, not just slow)
            self.m.setObjective(self.w_total, GRB.MINIMIZE)
            self.m.Params.MIPGap, self.m.Params.MIPGapAbs = 0.0, 1e-4      # absolute gap: the target may be 0
            self.m.Params.MIPFocus = 1                     # stage 1: put the effort on finding smaller sum w
            self.m.optimize()
            self._check_solution()
            stage1 = {"w_star": self.m.ObjVal, "w_bound": max(0.0, self.m.ObjBound), "w_mip_gap_abs":
                      self.m.ObjVal - self.m.ObjBound, "w_status": self._status(), "w_time": self.m.Runtime}
            # Stage 2: among the prices that give the blockers no more than w_star, the cheapest for the community.
            for v in self.m.getVars():
                v.Start = v.X                                               # stage 1's solution is feasible
            self.m.addConstr(self.w_total <= stage1["w_star"] + 1e-4, name="lexicographic_w")
            self.m.setObjective(self.cost_expr, GRB.MINIMIZE)
            self.m.Params.MIPGap, self.m.Params.MIPGapAbs = self.mip_gap, 1e-10
            self.m.Params.MIPFocus = 0
        self.m.optimize()
        self._check_solution()
        res = self._collect()                          # same keys as R, I, C (Question 1)
        T, ids = self.T, self.ids
        res["status"] = self._status()
        res["mip_gap"] = self.m.MIPGap
        res["solve_time"] = self.m.Runtime + stage1.get("w_time", 0.0)
        res.update(stage1)
        if lexicographic:
            # what the slack model says about the requirement
            res["IR_verdict"] = ("met" if stage1["w_star"] <= 1e-3 else
                                 "impossible (proven)" if stage1["w_bound"] > 1e-3 else
                                 "not met, not proven impossible (time limit)")
        res["n_binaries"] = self.m.NumBinVars
        # the price every member sees; with discrimination, res["x"] is the average over the members (for printing)
        res["x_member"] = {i: np.array([self.price(i, t).X for t in T]) for i in ids}
        res["x"] = np.mean([res["x_member"][i] for i in ids], axis=0)
        res["mu"] = {i: self.duals[i]["mu"].X for i in ids}
        # what each member pays the manager (x_t q_{i,t}) and its total cost (payment + PV + disutility)
        res["payment"] = {i: float(res["x_member"][i] @ res["net"][i]) for i in ids}
        res["member_cost"] = {i: res["payment"][i] + res["own_cost"][i] for i in ids}
        res["dual_obj"] = {i: self.dual_obj[i].getValue() for i in ids}        # equals member_cost
        res["collected"] = sum(res["payment"].values())                        # members -> manager
        res["paid"] = self.dso_cost.getValue()                                 # manager -> DSO
        res["ir_slack"] = {i: self.w[i].X for i in self.w}                     # soft IR: extra paid vs alone
        return res
    
    def _status(self):
        return "OPTIMAL" if self.m.Status == GRB.OPTIMAL else "TIME_LIMIT"

    def _check_solution(self):
        ok = self.m.Status == GRB.OPTIMAL or (self.m.Status == GRB.TIME_LIMIT and self.m.SolCount > 0)
        if not ok:
            raise RuntimeError(f"Model {self.name}: no solution (Gurobi status {self.m.Status}; 3 = infeasible)")

# --- IR benchmark -------------------------------------------------------------------------------------------
def ir_benchmark(com):
    """The benchmark of individual rationality: each member's cost under its own individual contract, M^I
     Returns {member: cost [DKK]}."""
    return CommunityModel.I(com).solve()["member_cost"]


def cost_no_contract(com):
    """Each member's cost without any contract, M^R: not imposed, only reported (worse_off_vs_R)."""
    return CommunityModel.R(com).solve()["member_cost"]

# --- validation -------------------------------------------------------------------------------------------
def member_alone(d, x, extra=None):
    """Member d's own LP at the posted prices x, built with the same add_member as Question 1.
    Returns the model, its variables and its cost expression (payment + PV + disutility)."""
    m = gp.Model(f"{d.consumer_id} alone")
    m.Params.OutputFlag = 0
    v, c, net, own_cost = add_member(m, d, d.consumer_id)
    cost = gp.quicksum(x[t] * net[t] for t in range(d.n_hours)) + own_cost
    m.setObjective(cost, GRB.MINIMIZE)
    return m, v, cost


def indifferent_member_hours(com, x, tol=1e-7, min_range=1e-3):
    """Member-hours where the member's best response is not unique at the prices x. Fix the member's cost at its optimum,
    then find the smallest and largest load it could choose.
    Returns {(member, hour): (min load, max load)}."""
    out = {}
    for d in com.members:
        m, v, cost = member_alone(d, x)
        m.optimize()
        best = m.ObjVal
        m.addConstr(cost <= best + tol)                     # stay optimal for the member
        for t in range(d.n_hours):
            bounds = []
            for sense in (GRB.MINIMIZE, GRB.MAXIMIZE):
                m.setObjective(v["load"][t], sense)
                m.optimize()
                bounds.append(m.ObjVal)
            if bounds[1] - bounds[0] > min_range:            # ignore ranges created by the solver's tolerances
                out[d.consumer_id, t] = (round(bounds[0], 3), round(bounds[1], 3))
    return out


def summarize_indifference(model, res, ind, path=None):
    """Show the indifferent member-hours and measure the risk of the optimistic assumption. What if indifferent
    members broke their ties against the manager?

    Prints (1) a table of indifferent hours per member, by slope class and asset class, (2) per hour how many
    members are indifferent, the extra import if all of them chose their highest optimal load in that hour and the
    resulting import above the cap. Each hour is taken on its own (an upper bound for that hour, not a scenario for
    the whole day)."""
    com, T = model.com, list(model.T)
    cap = com.contract.capacity_limit_kW
    alpha = com.contract.penalty_DKK_per_kWh
    rows = []
    for (i, t), (lo, hi) in ind.items():
        chosen = model.member_vars[i]["load"][t].X
        rows.append({"member": i, "hour": t, "min_load": lo, "max_load": hi, "chosen_load": round(chosen, 3),
                     "room_up": max(0.0, hi - chosen)})
    df = pd.DataFrame(rows, columns=["member", "hour", "min_load", "max_load", "chosen_load", "room_up"])
    if path is not None:
        df.to_csv(path, index=False)

    # (1) indifferent hours per member: rows = slope class (L1 most flexible ... L4 stiffest), columns = assets
    def assets(d):
        return {(False, False): "no asset", (True, False): "PV", (False, True): "battery",
                (True, True): "PV + battery"}[(d.has_pv, d.has_battery)]
    counts = {(f"L{d.slope_class} (c^L={d.linear_disutility})", assets(d)): int((df["member"] == d.consumer_id).sum())
              for d in com.members}
    table = pd.Series(counts).unstack().reindex(columns=["no asset", "PV", "battery", "PV + battery"]).fillna(0)
    print(f"Indifferent member-hours: {len(df)} in total. Hours per member (out of {len(T)}):")
    print(table.astype(int).to_string())

    # (2) per hour: the risk of the optimistic tie-break
    print("\nhour  indifferent  extra import if ties go up [kWh]  import above cap then [kWh]")
    worst_total = 0.0
    for t in T:
        d_t = df[df["hour"] == t]
        if d_t.empty:
            continue
        extra = d_t["room_up"].sum()
        above = max(0.0, res["P_imp"][t] + extra - cap[t])
        worst_total += above
        print(f"{t:>4} {len(d_t):>12} {extra:>32.2f} {above:>28.2f}")
    print(f"If every hour went wrong on its own: up to {worst_total:.1f} kWh above the cap in total, "
          f"i.e. up to {alpha * worst_total:.0f} DKK of penalty (alpha = {alpha:g} DKK/kWh), "
          f"against a community cost of {res['cost']:.2f} DKK.")
    return df


def _val(e):
    return e.X if isinstance(e, gp.Var) else e.getValue()


def validate_dp(model, res, res_C=None, tol=1e-5):
    """The five checks from week's 7 homework, in her order, then three checks specific to
    M^DP. Every check is always printed (with "not applicable" when it does not apply), so the numbering never jumps.
        1. status                          5. each member re-solved alone
        2. KKT residuals                   6. strong duality
        3. complementarity                 7. budget balance
        4. big-M not binding               8. against M^C                      """
    ok = True
    # 1. status ------------------------------------------------------------------------------------------------
    print(f"1. status: {res['status']}, MIP gap {res['mip_gap']:.1e}, {res['n_binaries']} binaries, "
          f"{res['solve_time']:.1f} s")

    # 2. KKT residuals: primal feasibility, stationarity, dual feasibility (signs) ------------------------------
    def violation(c):
        """How much constraint c is violated at the solution (0 if satisfied). Gurobi's Slack = rhs - lhs."""
        if c.Sense == "=":
            return abs(c.Slack)
        return max(0.0, -c.Slack) if c.Sense == "<" else max(0.0, c.Slack)
    stat = [violation(c) for c in model.m.getConstrs() if "_stat_" in c.ConstrName]
    prim = [violation(c) for c in model.m.getConstrs() if "_stat_" not in c.ConstrName]
    prim.append(max(max(0.0, v.LB - v.X, v.X - v.UB) for v in model.m.getVars()))          # variable bounds
    signs = [var.X for D in model.duals.values() for key, mult in D.items()
             if key not in ("lam", "theta", "sig")                                         # free multipliers
             for var in (mult.values() if hasattr(mult, "values") else [mult])]
    r_prim, r_stat, r_sign = max(prim), max(stat), max(0.0, -min(signs))
    k_ok = max(r_prim, r_stat, r_sign) <= tol
    ok &= k_ok
    print(f"2. KKT residuals: primal feasibility {r_prim:.1e}, stationarity {r_stat:.1e}, "
          f"dual feasibility (signs) {r_sign:.1e}  ->  {'OK' if k_ok else 'VIOLATED'}")

    # 3. complementarity: a * b = 0 for every pair --------------------------------------------------------------
    worst = max(abs(_val(a) * _val(b)) for _, a, b, _ in model.pairs)
    ok &= worst <= tol
    print(f"3. complementarity: max |a*b| = {worst:.1e}  ->  {'OK' if worst <= tol else 'VIOLATED'}")

    # 4. big-M: no disjunctive constraint may be binding (otherwise M, not the problem, decided the solution) ----
    if model.method == "bigM":
        ra = max(_val(a) / M_P for _, a, _, M_P in model.pairs)
        rb = max(_val(b) / model.M_dual for _, _, b, _ in model.pairs)
        m_ok = ra < 1 - 1e-6 and rb < 1 - 1e-6
        ok &= m_ok
        print(f"4. big-M: largest a/M_P = {ra:.3f}, largest b/M_D = {rb:.3f}  ->  {'OK' if m_ok else 'M TOO SMALL'}")
    else:
        print("4. big-M: not applicable (SOS1 has no M)")

    # 5. every member re-solved alone at the posted prices: its schedule must cost what its optimum costs --------
    worst_gap, different = 0.0, []
    for d in model.com.members:
        m, v, cost = member_alone(d, res["x_member"][d.consumer_id])
        m.optimize()
        worst_gap = max(worst_gap, abs(res["member_cost"][d.consumer_id] - m.ObjVal))
        if max(abs(v["load"][t].X - model.member_vars[d.consumer_id]["load"][t].X) for t in model.T) > 1e-4:
            different.append(d.consumer_id)
    m_ok = worst_gap <= 1e-4
    ok &= m_ok
    print(f"5. members alone at the posted prices: largest cost difference {worst_gap:.1e} DKK  ->  "
          f"{'OK' if m_ok else 'A MEMBER IS NOT OPTIMAL'}"
          + (f"; {len(different)} members have another optimal schedule (indifferent)" if different else ""))

    # 6. strong duality : every member's total cost = its dual objective ----------------------------------------
    sd = max(abs(res["dual_obj"][i] - res["member_cost"][i]) for i in res["member_cost"])
    ok &= sd <= 1e-4
    print(f"6. strong duality: largest |dual objective - total cost| = {sd:.1e} DKK  ->  "
          f"{'OK' if sd <= 1e-4 else 'VIOLATED'}")

    # 7. budget balance -----------------------------------------------------------------------------------------
    if model.budget_balance:
        bb = abs(res["collected"] - res["paid"])
        ok &= bb <= 1e-4
        print(f"7. budget balance: collected {res['collected']:.2f}, paid {res['paid']:.2f} DKK  ->  "
              f"{'OK' if bb <= 1e-4 else 'VIOLATED'}")
    else:
        print(f"7. budget balance: not imposed (collected {res['collected']:.2f}, paid {res['paid']:.2f} DKK)")

    # 8. against M^C : same cost? how do the prices compare? ----------------------------------------------------
    if res_C is not None and model.discriminate:
        print(f"8. against M^C: cost DP - C = {res['cost'] - res_C['cost']:.4f} DKK (per-member prices: "
              f"no single price profile to compare)")
    elif res_C is not None:
        dc = res["cost"] - res_C["cost"]
        shape = (res["x"] - res["x"].mean()) - (res_C["price"] - res_C["price"].mean())
        print(f"8. against M^C: cost DP - C = {dc:.4f} DKK; largest difference in price shape "
              f"{np.abs(shape).max():.3f} DKK/kWh; mean price DP {res['x'].mean():.3f} vs C {res_C['price'].mean():.3f}")

    if not ok:
        print("VERDICT: solution NOT validated")
    elif res["status"] != "OPTIMAL":
        print(f"VERDICT: a valid M^DP solution (every member reacts optimally), but NOT proven optimal: the solver "
              f"stopped at its time limit with a gap of {res['mip_gap']:.1e}. Do not use it as the result.")
    else:
        print("VERDICT: solution validated")
    return ok

def check_C_prices(com, res_C, method="bigM", *, time_limit=600):
    """Post M^C's internal prices (the duals of Q1) as x_t and solve M^DP with x fixed. It's expected the same cost as M^C,
    because M^C's KKT conditions split into every member's KKT conditions at x = the duals of C."""
    _, res = solve_experiment(com, "fixed C prices", method, time_limit, fixed_prices=res_C["price"])
    if res is None:
        return None
    same = abs(res['cost'] - res_C['cost']) <= 1e-4
    if same:
        verdict = "OK: C's prices support a dispatch with the central dispatch cost"
    elif res["status"] == "OPTIMAL":
        verdict = "optimal cost differs from central dispatch"
    else:
        verdict = "inconclusive: the solve stopped before demonstrating a match"
    print(f"9. Post model C's internal prices (Q1) as x_t and let every member react on its own:\n"
          f"   community cost {res['cost']:.2f} DKK, under central dispatch {res_C['cost']:.2f} DKK  ->  {verdict}")
    return res


# --- run --------------------------------------------------------------------------------------------------------------------
def member_table(com, res, benchmark):
    """Per member: slope class, assets, cost under its individual contract (the IR benchmark), cost in M^DP, gain,
    and the IR slack if any."""
    rows = []
    for d in com.members:
        i = d.consumer_id
        rows.append({"member": i, "slope class": f"L{d.slope_class}",
                     "assets": {(False, False): "-", (True, False): "PV", (False, True): "B",
                                (True, True): "PV+B"}[(d.has_pv, d.has_battery)],
                     "alone [DKK]": benchmark[i], "in DP [DKK]": res["member_cost"][i],
                     "gain [DKK]": benchmark[i] - res["member_cost"][i],
                     "extra needed w [DKK]": res["ir_slack"].get(i, 0.0)})
    df = pd.DataFrame(rows).set_index("member")
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(2) + 0.0          # + 0.0 turns -0.0 into 0.0
    return df


def set_start(model, previous):
    """Give Gurobi the solution of a previous experiment as a starting point. The models are built
    the same way, so their variables have the same names. If the start satisfies the new constraints (e.g. the
    budget-balanced solution in the soft IR model, with w_i = what each member pays above its cost alone), Gurobi
    has a solution from the first second, if not, it tries to repair it."""
    for v in model.m.getVars():
        old = previous.m.getVarByName(v.VarName)
        if old is not None:
            v.Start = old.X
    if model.discriminate and not previous.discriminate:   # the uniform price is a valid per-member price
        for i in model.ids:
            for t in model.T:
                model.x[i, t].Start = previous.x[t].X
    if model.soft_ir and model.benchmark is not None:
        for i, w in model.w.items():               # w_i = how much more than alone member i pays at the start
            cost_i = previous.dual_obj[i].getValue()
            w.Start = max(0.0, cost_i - model.benchmark[i])


def solve_experiment(com, name, method, time_limit, start=None, *, fixed_prices=None, **options):
    """Solve one experiment. If it is infeasible, or no solution is found within the time limit, say so and return
    (model, None). `start`: a solved PricingModel whose solution is used as a starting point."""
    model = PricingModel(com, method=method, time_limit=time_limit, **options)
    model.build()
    model.m.Params.DualReductions = 0           # so that Gurobi reports INFEASIBLE, not "infeasible or unbounded"
    if fixed_prices is not None:
        for t in model.T:
            model.x[t].LB = model.x[t].UB = float(fixed_prices[t])
    if start is not None:
        set_start(model, start)
    try:
        res = model.solve()
    except RuntimeError:
        if model.m.Status == GRB.INFEASIBLE:
            print(f"=== {name}: INFEASIBLE: no prices satisfy all these requirements ===\n")
            return model, None
        if model.m.Status == GRB.TIME_LIMIT:     # status 9 with no solution at all
            print(f"=== {name}: NO SOLUTION FOUND within {time_limit:g} s (not proven infeasible) ===\n")
            return model, None
        raise
    return model, res


def solve_uniform_ir(com, name, method, time_limit, start, benchmark):
    """BB + IR with one uniform price, the hard case: soft IR, solved in two stages (min sum w, then min cost),
    started from the budget-balanced solution (feasible here, with w_i = what each member pays above its benchmark)."""
    return solve_experiment(com, name, method, time_limit, start=start, budget_balance=True,
                            benchmark=benchmark, soft_ir=True)


def step_summary(name, res, res_C, benchmark, cap, cost_R=None):
    """One row of the steps table: community, manager, members and DSO points of view. IR is imposed against
    `benchmark`; with cost_R (each member's cost without contract) it is also reported against M^R."""
    worse = [i for i in benchmark if res["member_cost"][i] > benchmark[i] + 1e-4]
    worse_R = [i for i in cost_R if res["member_cost"][i] > cost_R[i] + 1e-4] if cost_R else []
    return {"step": name, "status": res["status"], "mip_gap": res["mip_gap"], "time_s": res["solve_time"],
            # community
            "cost": res["cost"], "loss_vs_C": res["cost"] - res_C["cost"],
            "value_vs_best_alone": sum(benchmark.values()) - res["cost"],
            # manager
            "collected": res["collected"], "paid_DSO": res["paid"], "manager_keeps": res["collected"] - res["paid"],
            # members
            "worse_off": len(worse), "worse_off_list": " ".join(worse),
            "worse_off_vs_R": len(worse_R), "worse_off_vs_R_list": " ".join(worse_R),
            "w_total": sum(res["ir_slack"].values()) if res["ir_slack"] else np.nan,
            "w_bound": res.get("w_bound", np.nan), "IR_verdict": res.get("IR_verdict", ""),
            # DSO
            "exceedance_kWh": float(np.maximum(res["P_imp"] - cap, 0).sum()), "peak_kW": float(res["P_imp"].max())}


def run_base_case(com, out, *, day="d1", method="bigM", time_limit=15, skip_indifference=False):
    """The four steps on one community: cap only, + budget balance, + IR with a uniform price, + IR
    with per-member prices, each started from the previous one. Saves the tables in `out`."""
    from src.plotting import plot_q2_base_case

    cap = com.contract.capacity_limit_kW
    tag = f"{method}_{day}"
    res_C = CommunityModel.C(com).solve()
    bench = ir_benchmark(com)                                         # each member's IR benchmark: M^I
    cost_R = cost_no_contract(com)                                    # also reported: each member's cost without contract
    print(f"IR benchmark (individual contracts, M^I): sum {sum(bench.values()):.2f} DKK vs C^C = {res_C['cost']:.2f} DKK")

    # ---------------------------------------------------------------- step 1: cap only
    model, res = solve_experiment(com, "cap only", method, time_limit)
    if res is None:
        return None
    print(f"=== Step 1: cap only ({method}), day {day} ===")
    print(f"community cost: DP {res['cost']:.2f} DKK, C {res_C['cost']:.2f} DKK")
    print("hour  p_t   x_t(DP)  x_t(C)   import DP  import C   cap")
    for t in model.T:
        print(f"{t:>4} {com.energy_price[t]:5.2f} {res['x'][t]:8.3f} {res_C['price'][t]:8.3f} "
              f"{res['P_imp'][t]:10.2f} {res_C['P_imp'][t]:9.2f} {cap[t]:6.2f}")
    validate_dp(model, res, res_C)
    check_C_prices(com, res_C, method=method, time_limit=time_limit)
    pd.DataFrame({"hour": list(model.T), "p": com.energy_price, "x_DP": res["x"], "x_C": res_C["price"],
                  "P_imp_DP": res["P_imp"], "P_imp_C": res_C["P_imp"], "cap": cap}
                 ).to_csv(out / f"cap_only_{tag}.csv", index=False)
    if not skip_indifference:
        print()
        ind = indifferent_member_hours(com, res["x"])
        summarize_indifference(model, res, ind, path=out / f"indifferent_{tag}.csv")
    print(f"manager: collects {res['collected']:.2f}, pays the DSO {res['paid']:.2f}, "
          f"keeps {res['collected'] - res['paid']:.2f} DKK")
    table = member_table(com, res, bench)
    print(table.to_string(), "\n")
    table.to_csv(out / f"members_1_{tag}.csv")
    steps = {"1. cap only": (model, res)}

    # ---------------------------------------------------------------- steps 2 to 4, each started from the previous
    # IR is solved in two stages (min sum w, then min cost): stage 1 tells whether IR is impossible or only slow.
    options = {
        "2. + budget balance": dict(budget_balance=True),
        "3. + IR, uniform price": dict(budget_balance=True, benchmark=bench, soft_ir=True),
        "4. + IR, per-member prices": dict(budget_balance=True, benchmark=bench, soft_ir=True, discriminate=True),
    }
    previous = model
    for name, opt in options.items():
        if name.startswith("3."):
            model, res = solve_uniform_ir(com, name, method, time_limit, previous, bench)
        else:
            model, res = solve_experiment(com, name, method, time_limit, start=previous, **opt)
        if res is None:
            continue
        previous = model
        print(f"=== Step {name} ===")
        print(f"community cost: DP {res['cost']:.2f} DKK, C {res_C['cost']:.2f} DKK "
              f"(efficiency loss {res['cost'] - res_C['cost']:.2f} DKK)")
        if "IR_verdict" in res:
            print(f"stage 1: sum w = {res['w_star']:.3f} DKK, best bound {res['w_bound']:.3f} DKK "
                  f"[{res['w_status']}] -> IR {res['IR_verdict']}")
        print("posted prices x_t:", np.round(res["x"], 3))
        if opt.get("discriminate"):
            spread = np.max([res["x_member"][i] for i in res["x_member"]], axis=0) - \
                     np.min([res["x_member"][i] for i in res["x_member"]], axis=0)
            print("  (average over the members; largest difference between two members' prices per hour:",
                  np.round(spread, 3), ")")
        print(f"manager: collects {res['collected']:.2f}, pays the DSO {res['paid']:.2f}, "
              f"keeps {res['collected'] - res['paid']:.2f} DKK")
        above = res["above"]
        print(f"import above the cap: {above.sum():.2f} kWh in hours {[int(t) for t in np.where(above > 1e-6)[0]]}, "
              f"penalty {com.contract.penalty_DKK_per_kWh * above.sum():.2f} DKK, peak {res['P_imp'].max():.2f} kW")
        validate_dp(model, res, res_C)
        table = member_table(com, res, bench)
        print(table.to_string())
        blockers = table[table["extra needed w [DKK]"] > 1e-4]
        if not blockers.empty:
            print(f"BLOCKING members (pay more than their individual contract even at the best prices found): "
                  f"{list(blockers.index)}, in total {blockers['extra needed w [DKK]'].sum():.2f} DKK would have to "
                  f"be given to them")
        print()
        table.to_csv(out / f"members_{name.split('.')[0]}_{tag}.csv")
        steps[name] = (model, res)

    # ---------------------------------------------------------------- everything the report needs, saved
    summary = pd.DataFrame([step_summary(n, r, res_C, bench, cap, cost_R) for n, (_, r) in steps.items()])
    summary.to_csv(out / f"steps_summary_{tag}.csv", index=False)
    pd.DataFrame({n: r["P_imp"] for n, (_, r) in steps.items()} | {"cap": cap, "C": res_C["P_imp"]}
                 ).to_csv(out / f"steps_import_{tag}.csv", index_label="hour")
    for n, (_, r) in steps.items():                                   # prices seen by every member, per step
        pd.DataFrame(r["x_member"]).to_csv(out / f"prices_{n.split('.')[0]}_{tag}.csv", index_label="hour")
    pd.DataFrame({"member": list(bench), "cost_I": list(bench.values()), "cost_R": [cost_R[i] for i in bench]}
                 ).to_csv(out / f"benchmark_{tag}.csv", index=False)
    print("=== Summary (IR benchmark: individual contracts, M^I) ===")
    print(summary[["step", "status", "cost", "loss_vs_C", "manager_keeps", "worse_off", "worse_off_vs_R", "w_total", "w_bound",
                   "IR_verdict", "exceedance_kWh", "peak_kW", "time_s"]].round(3).to_string(index=False))
    plot_q2_base_case(com, out, tag, out / f"base_case_{tag}.png")
    return steps


# Sensitivity to the cap tightness

SENSITIVITY_VALUES = (1.0, 1.1, 1.14, 1.2, 1.25, 1.3, 1.32, 1.34, 1.36, 1.4, 1.5, 1.7, 2.0)
TOL = 1e-4


def model_C_metrics(com, res_C):
    """What the cap does in the central dispatch."""
    cap = com.contract.capacity_limit_kW
    beta = com.contract.tariff_discount_ratio
    P_imp, P_exp, x = res_C["P_imp"], res_C["P_exp"], res_C["price"]
    paid = res_C["cost_energy"] + res_C["cost_tariffs"] + res_C["cost_penalty"]   # manager -> DSO
    collected = float(x @ (P_imp - P_exp))                                       # members -> manager at C's prices
    import_price = np.asarray(com.energy_price) + (1 - beta) * com.import_tariff
    capped = (P_imp >= cap - 1e-6) & (x > import_price + 1e-6)       # hours where gamma_t > 0
    return {
        # hours where the cap BINDS: the import is at the cap AND the cap has a price (gamma_t > 0). An hour
        # that only touches the cap (import = cap, gamma_t = 0) is not counted.
        "binding_hours": int(capped.sum()),
        "binding_by_gamma": True,                                    # marks the definition above (see below)
        "rent_C": collected - paid,                                  # congestion rent = sum_t gamma_t cap_t
        "max_price_C": float(x.max()),                               # highest internal price
        "max_step_C": float((x - import_price).max()),               # largest gamma_t (price above import price)
        # steering gap = price of the tightest capped hour - price of the cheapest hour. It equals 2 c^L of the
        # last slope class needed (4.0 = L4, 2.0 = L3, 1.0 = L2, 0.5 = L1); 0 when the cap binds nowhere.
        "steer_gap_C": float(x[capped].max() - x.min()) if capped.any() else 0.0,
    }


def run_sweep_q2(com, values, method="bigM", time_limit=300):
    """One row per value of f: model C's metrics and the four steps of Section 2.4, each started from the previous
    one, with the IR benchmark recomputed for that cap."""
    rows = []
    for f in values:
        com_f = with_cap_factor(com, f)
        res_R = CommunityModel.R(com_f).solve()
        res_C = CommunityModel.C(com_f).solve()
        benchmark = ir_benchmark(com_f)                                # each member's IR benchmark, recomputed for f
        row = {"f": f, "cap_kW": float(com_f.contract.capacity_limit_kW[0]),
               "cost_R": res_R["cost"], "cost_C": res_C["cost"],
               "contract_value": res_R["cost"] - res_C["cost"],       # > 0: the community as a whole gains
               # > 0: the community beats the sum of its members' benchmarks (necessary for IR with BB)
               "value_vs_best": sum(benchmark.values()) - res_C["cost"],
               **model_C_metrics(com_f, res_C)}

        # experiment 1: cap only (does DP still reproduce C?)
        m1, r1 = solve_experiment(com_f, f"f={f} cap only", method, time_limit)
        row["exp1_cost"] = r1["cost"] if r1 else np.nan
        row["exp1_status"] = r1["status"] if r1 else "no solution"
        # "same cost" up to the solver's tolerance (MIP gap 1e-4 of the cost)
        row["exp1_reproduces_C"] = bool(r1 and abs(r1["cost"] - res_C["cost"]) <= max(1e-3, 2e-4 * res_C["cost"]))

        # experiment 2: + budget balance (started from experiment 1)
        m2, r2 = solve_experiment(com_f, f"f={f} + BB", method, time_limit, start=m1, budget_balance=True)
        if r2:
            row.update({"exp2_status": r2["status"], "exp2_gap": r2["mip_gap"],
                        "exp2_loss": r2["cost"] - res_C["cost"],
                        "exp2_worse_off": sum(r2["member_cost"][i] > benchmark[i] + TOL for i in benchmark)})
        else:
            row["exp2_status"] = "no solution"

        # experiment 3: + IR, soft version only (started from experiment 2)
        start = m2 if r2 else m1
        m3, r3 = solve_uniform_ir(com_f, f"f={f} + BB + IR (soft)", method, time_limit, start, benchmark)
        if r3:
            w = r3["ir_slack"]
            blockers = [i for i, v in w.items() if v > TOL]
            row.update({"exp3_status": r3["status"], "exp3_gap": r3["mip_gap"],
                        "exp3_w_status": r3["w_status"], "exp3_w_bound": r3["w_bound"],
                        "exp3_verdict": r3["IR_verdict"],
                        "exp3_loss": r3["cost"] - res_C["cost"],
                        "exp3_blockers": len(blockers), "exp3_w_total": sum(w.values()),
                        "exp3_blocker_list": " ".join(blockers),
                        "IR_feasible": len(blockers) == 0})
        else:
            row["exp3_status"] = "no solution"

        # experiment 4: the same requirements with one price per member (started from experiment 3)
        m4, r4 = solve_experiment(com_f, f"f={f} per-member prices + BB + IR (soft)", method, time_limit,
                                  start=m3 if r3 else start, budget_balance=True, benchmark=benchmark,
                                  soft_ir=True, discriminate=True)
        if r4:
            w4 = r4["ir_slack"]
            row.update({"exp4_status": r4["status"], "exp4_gap": r4["mip_gap"],
                        "exp4_w_status": r4["w_status"], "exp4_w_bound": r4["w_bound"],
                        "exp4_verdict": r4["IR_verdict"],
                        "exp4_loss": r4["cost"] - res_C["cost"], "exp4_w_total": sum(w4.values()),
                        "exp4_blocker_list": " ".join(i for i, v in w4.items() if v > TOL)})
        else:
            row["exp4_status"] = "no solution"
        # BB + IR (soft) gives the prices the same freedom as BB alone, so it can never cost less: if it does,
        # the BB run stopped at its time limit with a poor solution and must not be interpreted.
        row["exp2_suboptimal"] = bool(row.get("exp3_loss", np.inf) < row.get("exp2_loss", -np.inf) - 1e-3)
        rows.append(row)

        print(f"f = {f:.2f}: value of the contract {row['contract_value']:7.2f} | binding hours "
              f"{row['binding_hours']:2d} | rent {row['rent_C']:6.2f} | max price {row['max_price_C']:5.2f} | "
              f"BB loss {row.get('exp2_loss', np.nan):5.2f} ({row.get('exp2_worse_off', '-')} worse off) "
              f"[{row.get('exp2_status', '')}] | "
              f"IR loss {row.get('exp3_loss', np.nan):5.2f}, blockers {row.get('exp3_blockers', '-')}"
              f" ({row.get('exp3_blocker_list', '')}), w {row.get('exp3_w_total', np.nan):5.2f}"
              f" (bound {row.get('exp3_w_bound', np.nan):5.2f}: {row.get('exp3_verdict', '')})"
              f" | per-member prices: w {row.get('exp4_w_total', np.nan):5.2f}"
              f" [{row.get('exp4_status', '')}]", flush=True)
        if row["exp2_suboptimal"]:
            print(f"   WARNING f = {f:.2f}: BB + IR costs less than BB alone, so the BB run is NOT optimal "
                  f"(rerun this value with a longer --time-limit)", flush=True)
    return pd.DataFrame(rows)

# --- Regimes -----------------------------------------------------------------------------------------------------
REGIMES = {
    "I":   "community cannot beat the sum of its members' IR benchmarks: IR impossible with any prices",
    "II":  "contract worth it, but one uniform price cannot share it: blockers",
    "III": "BB + IR free: no blockers",
}


def regime(row):
    """Regime of one value of f. I: C costs more than the sum of the members' IR benchmarks (their individual
    contracts, M^I). III: the soft IR with a uniform price needs no slack (stage-1 verdict 'met').
    II: in between."""
    if row.get("value_vs_best", row["contract_value"]) < 0:
        return "I"
    if isinstance(row.get("exp3_verdict"), str) and row["exp3_verdict"]:
        return "III" if row["exp3_verdict"] == "met" else "II"
    return "III" if row.get("exp3_blockers", 1) == 0 else "II"


def regime_boundaries(df):
    """Values of f where the regime changes. I -> II: the break-even of the contract value (linear
    interpolation, the group's Q1 break_even). II -> III: midpoint between the last value with blockers and the
    first one without (blockers is a count, it cannot be interpolated; refine the grid to narrow it)."""
    d = df.sort_values("f").reset_index(drop=True)
    out = {}
    for k in range(len(d) - 1):
        a, b = d.loc[k, "regime"], d.loc[k + 1, "regime"]
        if a != b:
            if {a, b} == {"I", "II"} or {a, b} == {"I", "III"}:
                col = "value_vs_best" if "value_vs_best" in d else "contract_value"
                f0 = break_even(d.assign(model="C", contract_value=d[col]), "f", "C")
            else:
                f0 = 0.5 * (d.loc[k, "f"] + d.loc[k + 1, "f"])
            out[f"{a}->{b}"] = (f0, d.loc[k, "f"], d.loc[k + 1, "f"])
    return out


def regime_table(df):
    """Summary table grouped by regime (like A1's Table 7): the range of every metric within each regime."""
    cols = {"value_vs_best": "Gain vs individual contracts [DKK]", "contract_value": "Gain vs no contract [DKK]", "binding_hours": "Binding hours (gamma > 0)",
            "rent_C": "Congestion rent [DKK]", "steer_gap_C": "Steering gap [DKK/kWh]",
            "exp3_loss": "Cost of BB + IR [DKK]", "exp3_w_total": "Total w [DKK]",       
            "recovered_BB": "Value recovered with BB [%]", "recovered_IR": "Value recovered with BB + IR [%]",
            "exp4_w_total": "Total w, per-member prices [DKK]",
            "recovered_disc": "Value recovered, per-member prices [%]"}
    def rng(s, fmt):
        if s.isna().all():
            return "-"
        lo, hi = s.min(), s.max()
        return fmt.format(lo) if abs(hi - lo) < 1e-9 else f"{fmt.format(lo)} - {fmt.format(hi)}"
    table = {}
    for r in ("I", "II", "III"):
        d = df[df["regime"] == r]
        if d.empty:
            continue
        col = {"f range [-]": rng(d["f"], "{:.2f}")}
        for c, label in cols.items():
            col[label] = rng(d[c], "{:.0f}" if c == "binding_hours" else "{:.1f}" if c.startswith("recovered")
                             else "{:.2f}")
        table[f"Regime {r}"] = col
    return pd.DataFrame(table)


def load_all_runs(folder):
    """All sweeps saved so far (default and refined), one row per f. If a value was run twice, the most recent
    file wins (e.g. a rerun with a longer time limit)."""
    files = [p for p in [Path(folder) / "sensitivity_cap.csv"] if p.exists()]          # the first sweep
    files = sorted(files + list(Path(folder).glob("sensitivity_cap_run*.csv")), key=lambda p: p.stat().st_mtime)
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    df["f"] = df["f"].round(4)
    df["exp2_suboptimal"] = df["exp3_loss"] < df["exp2_loss"] - 1e-3                  # see run_sweep_q2
    df = df.drop_duplicates("f", keep="last").sort_values("f").reset_index(drop=True)
    exp4 = Path(folder) / "sensitivity_cap_exp4.csv"              # experiment 4 run on its own (--exp4-only)
    if exp4.exists():
        e4 = pd.read_csv(exp4)
        e4["f"] = e4["f"].round(4)
        df = df.drop(columns=[c for c in e4.columns if c != "f" and c in df]).merge(e4, on="f", how="left")
    return df


def loose_cap_check(com, values):
    """From which f does the cap bind in no hour? Model C only (an LP, a few seconds per value).
    The cap stops binding when it exceeds the peak import of model C without any cap, so the threshold is
    f* = peak import without cap / (cap at f = 1)."""
    rows = []
    for f in values:
        com_f = with_cap_factor(com, f)
        res_C = CommunityModel.C(com_f).solve()
        rows.append({"f": f, "cap_kW": float(com_f.contract.capacity_limit_kW[0]),
                     "peak_import_kW": float(res_C["P_imp"].max()), "cost_C": res_C["cost"],
                     **model_C_metrics(com_f, res_C)})
    com_free = with_cap_factor(com, 100.0)                            # a cap that can never bind
    peak = float(CommunityModel.C(com_free).solve()["P_imp"].max())
    f_star = peak / float(with_cap_factor(com, 1.0).contract.capacity_limit_kW[0])
    df = pd.DataFrame(rows)
    print(df[["f", "cap_kW", "peak_import_kW", "binding_hours", "rent_C", "steer_gap_C"]].round(2).to_string(index=False))
    print(f"Peak import of model C without a binding cap: {peak:.1f} kW -> the cap binds nowhere from f* = {f_star:.2f}")
    return df, f_star


def add_missing_C_metrics(df, com):
    """Sweeps saved before a model-C metric was added: solve model C again for those values of f (LP, fast)."""
    # missing: no steering gap yet, or binding hours counted with the old definition (import at the cap)
    missing = pd.Series(True, index=df.index)
    if "steer_gap_C" in df and "binding_by_gamma" in df:
        missing = df["steer_gap_C"].isna() | df["binding_by_gamma"].isna()
    for k in df.index[missing]:
        com_f = with_cap_factor(com, df.loc[k, "f"])
        for key, value in model_C_metrics(com_f, CommunityModel.C(com_f).solve()).items():
            df.loc[k, key] = value
    return df


def price_steps(df):
    """Values of f where the steering gap changes (the last slope class needed changes), as midpoints between
    grid points, with a label such as 'L4 -> L3'."""
    names = {4.0: "L4", 2.0: "L3", 1.0: "L2", 0.5: "L1"}
    d = df.sort_values("f").reset_index(drop=True)
    out = []
    for k in range(len(d) - 1):
        a, b = round(d.loc[k, "steer_gap_C"], 2), round(d.loc[k + 1, "steer_gap_C"], 2)
        if a != b:
            out.append((0.5 * (d.loc[k, "f"] + d.loc[k + 1, "f"]),
                        f"{names.get(a, f'{a:g}')} $\\to$ {names.get(b, f'{b:g}')}"))
    return out

def report(df, out, f_max, com, base_f=1.3):
    """Regimes, thresholds, table and figure from every sweep saved so far in `out`."""
    df = add_missing_C_metrics(df[df["f"] <= f_max + 1e-9].copy(), com)
    df["regime"] = df.apply(regime, axis=1)
    # "how much of the community's value these prices can recover" (assignment): (C^R - C^DP) / (C^R - C^C).
    # Only where it means something: the contract is worth something (regime II-III) and the run is proven
    # optimal; for BB + IR, only where IR is met (no slack w).
    worth = df["contract_value"] > 0
    ok_bb = worth & (df["exp2_status"] == "OPTIMAL")
    ok_ir = worth & (df["exp3_status"] == "OPTIMAL") & (df["exp3_w_total"] <= TOL)
    df["recovered_BB"] = (100 * (1 - df["exp2_loss"] / df["contract_value"])).where(ok_bb)
    df["recovered_IR"] = (100 * (1 - df["exp3_loss"] / df["contract_value"])).where(ok_ir)
    if "exp4_w_total" not in df:                       # sweeps saved before experiment 4 existed
        df["exp4_w_total"], df["exp4_loss"], df["exp4_status"] = np.nan, np.nan, "not run"
    ok_disc = worth & (df["exp4_status"] == "OPTIMAL") & (df["exp4_w_total"] <= TOL)
    df["recovered_disc"] = (100 * (1 - df["exp4_loss"] / df["contract_value"])).where(ok_disc)
    # experiment 1 (cap only): does DP reproduce model C at every f?
    if "exp1_reproduces_C" in df:
        rep_C = df["exp1_reproduces_C"].astype(str).str.lower() == "true"
        print("\nExperiment 1 (cap only) reproduces model C's cost: "
              + ("at every f" if rep_C.all() else f"NOT at f = {df.loc[~rep_C, 'f'].tolist()}"))
    print("\nRegimes:")
    for r, text in REGIMES.items():
        print(f"  {r:>3}: {text}: f = {list(df.loc[df['regime'] == r, 'f'])}")
    for k, (f0, lo, hi) in regime_boundaries(df).items():
        print(f"  boundary {k}: f = {f0:.3f} (between the grid points {lo:.2f} and {hi:.2f})")
    for f0, label in price_steps(df):
        print(f"  price step {label.replace(chr(36), '').replace(chr(92) + 'to', '->')}: f = {f0:.3f}")
    bad = df.loc[df["exp2_suboptimal"].astype(bool), "f"].tolist()
    if bad:
        print(f"  BB runs beaten by BB + IR (not optimal, left out of the figure): f = {bad}")
    table = regime_table(df)
    print("\n" + table.to_string())
    table.to_csv(out / "sensitivity_cap_regimes.csv")
    df.to_csv(out / "sensitivity_cap_all.csv", index=False)
    from src.plotting import plot_q2_sensitivity
    plot_q2_sensitivity(df, out / "sensitivity_cap.png", base=base_f)          # the report figure
    print(f"\nSaved {out}/sensitivity_cap_all.csv, sensitivity_cap_regimes.csv and sensitivity_cap.png/.pdf")


# Entry point (main.py q2)

def run(com, out, *, day="d1", method="bigM", time_limit=15, skip_indifference=False,
        sensitivity=False, values=None, plot_only=False, loose_cap=None):
    """Question 2, called by `python main.py q2 [options]`.

    default        the four steps on the base case
    sensitivity    the sweep of the cap factor over `values` (default SENSITIVITY_VALUES), then the
                   regimes, table and the figure from every sweep saved in results/q2/sensitivity/
    plot_only      Figures again from the saved CSVs, no solve
    loose_cap      model C alone at these cap factors: where the cap stops binding (no MILP)
    time_limit     seconds per MILP solve (per stage for the soft IR); the report uses 600 (base case) and 300 (sweep)
    """
    from src.plotting import plot_q2_base_case

    out = Path(out)
    sens = out / "sensitivity"                       # the sweep's own folder: never mixed with older runs in results/q2/
    out.mkdir(parents=True, exist_ok=True)
    sens.mkdir(parents=True, exist_ok=True)
    tag = f"{method}_{day}"
    if loose_cap:
        df_loose, _ = loose_cap_check(com, [float(v) for v in loose_cap])
        df_loose.to_csv(sens / "sensitivity_cap_loose.csv", index=False)
        print(f"Saved {sens}/sensitivity_cap_loose.csv")
        return df_loose
    if plot_only:
        if (out / f"cap_only_{tag}.csv").exists():
            plot_q2_base_case(com, out, tag, out / f"base_case_{tag}.png")
        if any(sens.glob("sensitivity_cap_run*.csv")):            # a sweep has been saved
            report(load_all_runs(sens), sens, 2.0, com)
        return None
    if sensitivity:
        values = [float(v) for v in values] if values else list(SENSITIVITY_VALUES)
        print(f"Sweep of the cap factor f over {values} ({method}, {time_limit:g} s per solve, IR benchmark M^I)")
        df = run_sweep_q2(com, values, method=method, time_limit=time_limit)
        name = ("sensitivity_cap_run" if tuple(values) == SENSITIVITY_VALUES
                else "sensitivity_cap_run_" + "_".join(f"{v:g}" for v in values))
        df.to_csv(sens / f"{name}.csv", index=False)
        print(f"Saved {sens}/{name}.csv")
        report(load_all_runs(sens), sens, 2.0, com)
        return df
    return run_base_case(com, out, day=day, method=method, time_limit=time_limit,
                         skip_indifference=skip_indifference)