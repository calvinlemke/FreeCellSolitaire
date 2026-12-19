import heapq
import itertools
import time
import csv
from collections import deque
from pathlib import Path

from aima.search import Node, Problem


SUITS = ("Hearts", "Diamonds", "Clubs", "Spades")
MAX_EXPANSIONS = 500000
BEAM_WIDTH = 1000
RUN_COUNT = 5
CSV_RESULTS_FILE = "freecell_agent_results.csv"


class SearchLimitReached(Exception):
    """Raised when an agent reaches the configured expansion limit."""


class FreeCellProblem(Problem):
    """FreeCell represented as an immutable AIMA search problem."""

    def __init__(self, initial_state, max_expansions=MAX_EXPANSIONS):
        columns, foundations, free_cells = initial_state
        initial = self._canonical_state(columns, foundations, free_cells)
        super().__init__(initial)
        self.max_expansions = max_expansions
        self.expansions = 0

    def actions(self, state):
        if (self.max_expansions is not None
                and self.expansions >= self.max_expansions):
            raise SearchLimitReached
        self.expansions += 1

        columns, foundations, free_cells = state
        moves = []
        # Find cards that can move to their foundations.
        for column_index, column in enumerate(columns):
            if column and self._can_move_to_foundation(
                    column[-1], foundations):
                moves.append(("move_to_foundation", column_index))

        for cell_index, card in enumerate(free_cells):
            if card is not None and self._can_move_to_foundation(
                    card, foundations):
                moves.append(("move_to_foundation", 8 + cell_index))

        # Move cards from columns into empty free cells.
        for column_index, column in enumerate(columns):
            if not column:
                continue
            for cell_index, cell in enumerate(free_cells):
                if cell is None:
                    moves.append(
                        ("move_to_free_cell", column_index, cell_index)
                    )
                    break

        # Move cards from free cells onto columns.
        for cell_index, card in enumerate(free_cells):
            if card is None:
                continue
            for column_index, column in enumerate(columns):
                if self._can_move_to_column(card, column):
                    moves.append(
                        ("move_to_column", 8 + cell_index, column_index)
                    )

        # Move cards between columns.
        for source_index, column in enumerate(columns):
            if not column:
                continue
            card = column[-1]
            for target_index, target_column in enumerate(columns):
                if (source_index != target_index
                        and self._can_move_to_column(card, target_column)):
                    moves.append(
                        ("move_to_column", source_index, target_index)
                    )

        return moves

    def result(self, state, action):
        columns, foundations, free_cells = state
        new_columns = [list(column) for column in columns]
        new_foundations = [list(pile) for pile in foundations]
        new_free_cells = list(free_cells)

        move_type = action[0]
        source_index = action[1]
        if source_index < 8:
            card = new_columns[source_index].pop()
        else:
            free_cell_index = source_index - 8
            card = new_free_cells[free_cell_index]
            new_free_cells[free_cell_index] = None

        if move_type == "move_to_foundation":
            foundation_index = SUITS.index(card[1])
            new_foundations[foundation_index].append(card)
        elif move_type == "move_to_free_cell":
            free_cell_index = action[2]
            new_free_cells[free_cell_index] = card
        elif move_type == "move_to_column":
            target_index = action[2]
            new_columns[target_index].append(card)

        return self._canonical_state(
            new_columns,
            {suit: new_foundations[index] for index, suit in enumerate(SUITS)},
            new_free_cells,
        )

    def goal_test(self, state):
        return sum(len(pile) for pile in state[1]) == 52

    @staticmethod
    def heuristic_remaining_plus_blockers(state):
        """Bound remaining moves using foundation moves and required unblocking."""
        columns, foundations, free_cells = state
        foundation_cards = sum(len(foundation) for foundation in foundations)
        remaining_cards = 52 - foundation_cards
        blockers_to_move = set()

        for column in columns:
            for index, card in enumerate(column[:-1]):
                if not FreeCellProblem._can_move_to_foundation(
                        card, foundations):
                    continue
                blockers_to_move.update(
                    blocked_card
                    for blocked_card in column[index + 1:]
                    if not FreeCellProblem._can_move_to_foundation(
                        blocked_card, foundations
                    )
                )

        return remaining_cards + len(blockers_to_move)

    @staticmethod
    def evaluate_state(state):
        """Score progress, accessible foundation moves, and useful tableau runs."""
        columns, foundations, free_cells = state
        foundation_cards = sum(len(foundation) for foundation in foundations)
        evaluation = 10 * foundation_cards

        # Slightly prefer foundations that are close in rank.
        for suit_index, foundation in enumerate(foundations):
            if not foundation:
                continue
            for other_index, other_foundation in enumerate(foundations):
                if (suit_index != other_index and other_foundation
                        and abs(len(foundation) - len(other_foundation)) <= 1):
                    evaluation += 0.25

        for column in columns:
            loop_count = 1
            for index in range(len(column) - 1):
                rank1, suit1 = column[index]
                rank2, suit2 = column[index + 1]
                if (int(rank1) + 1 == int(rank2)
                        and FreeCellProblem._color(suit1)
                        != FreeCellProblem._color(suit2)):
                    evaluation += 0.5 / loop_count
                    loop_count += 1
                else:
                    break

            if column:
                if FreeCellProblem._can_move_to_foundation(
                        column[-1], foundations):
                    evaluation += 2
                for card in column[:-1]:
                    suit_index = SUITS.index(card[1])
                    if int(card[0]) == len(foundations[suit_index]) + 1:
                        evaluation -= 2

        for cell in free_cells:
            if cell is None:
                evaluation += 0.5
            else:
                evaluation -= 0.5
                if FreeCellProblem._can_move_to_foundation(cell, foundations):
                    evaluation += 2

        return evaluation

    @staticmethod
    def evaluate_foundation_progress(state):
        """Prefer states with more cards already placed in foundations."""
        _, foundations, _ = state
        return sum(len(foundation) for foundation in foundations)

    @staticmethod
    def evaluate_foundation_progress_and_options(state):
        """Quickly score foundation progress, available foundation moves, and cells."""
        columns, foundations, free_cells = state
        foundation_cards = sum(len(foundation) for foundation in foundations)
        available_foundation_moves = sum(
            bool(column) and FreeCellProblem._can_move_to_foundation(
                column[-1], foundations
            )
            for column in columns
        )
        available_foundation_moves += sum(
            card is not None and FreeCellProblem._can_move_to_foundation(
                card, foundations
            )
            for card in free_cells
        )
        empty_free_cells = sum(card is None for card in free_cells)
        return (
            10 * foundation_cards
            + 2 * available_foundation_moves
            + 0.5 * empty_free_cells
        )

    @staticmethod
    def evaluate_tableau_and_free_cells(state):
        """Score descending alternating-color runs and empty free cells."""
        columns, _, free_cells = state
        evaluation = sum(cell is None for cell in free_cells)

        for column in columns:
            loop_count = 1
            for index in range(len(column) - 1):
                rank1, suit1 = column[index]
                rank2, suit2 = column[index + 1]
                if (int(rank1) + 1 == int(rank2)
                        and FreeCellProblem._color(suit1)
                        != FreeCellProblem._color(suit2)):
                    evaluation += 0.5 / loop_count
                    loop_count += 1
                else:
                    break

        return evaluation

    @staticmethod
    def _canonical_state(columns, foundations, free_cells):
        # Column and free-cell positions do not affect the FreeCell rules.
        sorted_columns = tuple(sorted(tuple(column) for column in columns))
        sorted_free_cells = tuple(sorted(
            free_cells,
            key=lambda card: (card is not None, card or ("", "")),
        ))
        sorted_foundations = tuple(
            tuple(foundations[suit]) for suit in SUITS
        )
        return sorted_columns, sorted_foundations, sorted_free_cells

    @staticmethod
    def _can_move_to_foundation(card, foundations):
        rank, suit = card
        foundation = foundations[SUITS.index(suit)]
        if not foundation:
            return rank == "1"
        return int(foundation[-1][0]) + 1 == int(rank)

    def _can_move_to_column(self, card, target_column):
        if not target_column:
            return True
        rank, suit = card
        target_rank, target_suit = target_column[-1]
        return (
            int(rank) + 1 == int(target_rank)
            and self._color(suit) != self._color(target_suit)
        )

    @staticmethod
    def _color(suit):
        return "red" if suit in ("Hearts", "Diamonds") else "black"

    @staticmethod
    def heuristic(state):
        return 52 - sum(len(foundation) for foundation in state[1])

    


def breadth_first_search(problem):
    """Breadth-first graph search with constant-time frontier membership."""
    first_node = Node(problem.initial)
    if problem.goal_test(first_node.state):
        return first_node

    frontier = deque([first_node])
    frontier_states = {first_node.state}
    explored = set()

    while frontier:
        node = frontier.popleft()
        frontier_states.remove(node.state)
        explored.add(node.state)

        for child in node.expand(problem):
            if child.state in explored or child.state in frontier_states:
                continue
            if problem.goal_test(child.state):
                return child
            frontier.append(child)
            frontier_states.add(child.state)

    return None


def depth_first_search(problem):
    """Depth-first graph search with constant-time frontier membership."""
    first_node = Node(problem.initial)
    frontier = [first_node]
    frontier_states = {first_node.state}
    explored = set()

    while frontier:
        node = frontier.pop()
        frontier_states.remove(node.state)
        if problem.goal_test(node.state):
            return node
        explored.add(node.state)

        for child in node.expand(problem):
            if child.state in explored or child.state in frontier_states:
                continue
            frontier.append(child)
            frontier_states.add(child.state)

    return None


def iterative_deepening_dfs(problem):
    """Run depth-limited DFS repeatedly, increasing the depth bound each pass."""
    initial_node = Node(problem.initial)
    if problem.goal_test(initial_node.state):
        return initial_node

    depth_limit = 0
    while True:
        frontier = [(initial_node, frozenset((initial_node.state,)))]
        cutoff_reached = False

        while frontier:
            node, path_states = frontier.pop()
            if problem.goal_test(node.state):
                return node

            if node.depth == depth_limit:
                cutoff_reached = True
                continue

            for child in node.expand(problem):
                if child.state in path_states:
                    continue
                frontier.append(
                    (child, path_states | frozenset((child.state,)))
                )

        if not cutoff_reached:
            return None
        depth_limit += 1


def best_first_search(problem, score, allow_reopen=False):
    """Best-first graph search with indexed frontier state lookup."""
    next_order = itertools.count()
    first_node = Node(problem.initial)
    first_score = score(first_node)
    frontier = [(first_score, next(next_order), first_node)]
    frontier_nodes = {first_node.state: first_node}
    frontier_scores = {first_node.state: first_score}
    explored_costs = {}

    while frontier:
        current_score, _, node = heapq.heappop(frontier)
        if frontier_nodes.get(node.state) is not node:
            continue

        del frontier_nodes[node.state]
        del frontier_scores[node.state]
        if problem.goal_test(node.state):
            return node
        explored_costs[node.state] = node.path_cost

        for child in node.expand(problem):
            previous_expanded_cost = explored_costs.get(child.state)
            if previous_expanded_cost is not None:
                if (not allow_reopen
                        or child.path_cost >= previous_expanded_cost):
                    continue
                del explored_costs[child.state]

            child_score = score(child)
            previous_score = frontier_scores.get(child.state)
            if previous_score is not None and child_score >= previous_score:
                continue

            frontier_nodes[child.state] = child
            frontier_scores[child.state] = child_score
            heapq.heappush(
                frontier, (child_score, next(next_order), child)
            )

    return None


def beam_search(problem, heuristic, beam_width=BEAM_WIDTH):
    """Search layer by layer, keeping the highest-ranked states."""
    first_node = Node(problem.initial)
    if problem.goal_test(first_node.state):
        return first_node

    beam = [first_node]
    visited = {first_node.state}

    while beam:
        next_layer = {}
        for node in beam:
            for child in node.expand(problem):
                if child.state in visited:
                    continue
                visited.add(child.state)
                if problem.goal_test(child.state):
                    return child
                next_layer[child.state] = child

        beam = sorted(
            next_layer.values(),
            key=lambda node: heuristic(node.state),
            reverse=True,
        )[:beam_width]

    return None


def greedy_best_first_search(problem):
    return best_first_search(
        problem, lambda node: -problem.evaluate_state(node.state)
    )


def a_star_search(problem):
    return best_first_search(
        problem,
        lambda node: (
            node.path_cost + problem.heuristic(node.state),
            -problem.evaluate_state(node.state),
        ),
        allow_reopen=True,
    )


def compare_heuristics(initial_state, max_expansions=MAX_EXPANSIONS):
    """Compare heuristic scores using the same greedy best-first search."""
    heuristics = (
        ("Foundation progress", FreeCellProblem.evaluate_foundation_progress),
        (
            "Tableau runs and empty cells",
            FreeCellProblem.evaluate_tableau_and_free_cells,
        ),
        ("User evaluation", FreeCellProblem.evaluate_state),
    )
    results = []

    print(
        "\nHeuristic comparison using greedy best-first "
        f"(maximum expansions: {max_expansions})"
    )
    for name, heuristic in heuristics:
        problem = FreeCellProblem(initial_state, max_expansions)
        start = time.perf_counter()
        try:
            solution_node = best_first_search(
                problem, lambda node: -heuristic(node.state)
            )
            status = "solved" if solution_node is not None else "no solution"
            solution_length = (
                len(solution_node.solution())
                if solution_node is not None else None
            )
        except SearchLimitReached:
            solution_node = None
            status = "expansion limit reached"
            solution_length = None
        except KeyboardInterrupt:
            solution_node = None
            status = "skipped by Ctrl+C"
            solution_length = None
        elapsed = time.perf_counter() - start

        result = {
            "heuristic": name,
            "status": status,
            "seconds": elapsed,
            "expansions": problem.expansions,
            "solution_length": solution_length,
        }
        results.append(result)
        solution_text = (
            f", {solution_length} moves"
            if solution_length is not None else ""
        )
        print(
            f"{name}: {status}{solution_text}; "
            f"{elapsed:.6f} seconds; {problem.expansions} expansions"
        )

    return results


def compare_agents_once(initial_state, max_expansions=MAX_EXPANSIONS):
    """Compare uninformed searches and categorized heuristic variants."""
    admissible_heuristics = (
        ("A1 remaining foundation cards", FreeCellProblem.heuristic),
        (
            "A2 foundation cards plus required unblocking",
            FreeCellProblem.heuristic_remaining_plus_blockers,
        ),
    )
    state_evaluations = (
        (
            "E1 tableau runs/free cells",
            FreeCellProblem.evaluate_tableau_and_free_cells,
        ),
        ("E2 detailed user evaluation", FreeCellProblem.evaluate_state),
    )
    searches = [
        ("Breadth-first", breadth_first_search),
        ("Depth-first", depth_first_search),
        ("Iterative deepening DFS", iterative_deepening_dfs),
    ]

    for evaluation_name, evaluation in state_evaluations:
        searches.append((
            f"Beam {evaluation_name} (width {BEAM_WIDTH})",
            lambda problem, evaluation=evaluation: beam_search(
                problem, evaluation, BEAM_WIDTH
            ),
        ))

    for evaluation_name, evaluation in state_evaluations:
        searches.append((
            f"Greedy {evaluation_name}",
            lambda problem, evaluation=evaluation: best_first_search(
                problem, lambda node: -evaluation(node.state)
            ),
        ))

    for heuristic_name, heuristic in admissible_heuristics:
        searches.append((
            f"A* {heuristic_name}",
            lambda problem, heuristic=heuristic: best_first_search(
                problem,
                lambda node: node.path_cost + heuristic(node.state),
                allow_reopen=True,
            ),
        ))

    results = []

    print(
        "\nAgent comparison "
        f"(maximum expansions: {max_expansions}; beam width: {BEAM_WIDTH})"
    )
    for name, search in searches:
        problem = FreeCellProblem(initial_state, max_expansions)
        start = time.perf_counter()
        try:
            solution_node = search(problem)
            status = "SOLVED" if solution_node is not None else "FAILED"
            solution_length = (
                len(solution_node.solution()) if solution_node is not None else None
            )
        except SearchLimitReached:
            solution_node = None
            status = "LIMIT"
            solution_length = None
        except KeyboardInterrupt:
            solution_node = None
            status = "SKIPPED"
            solution_length = None
        elapsed = time.perf_counter() - start

        result = {
            "agent": name,
            "status": status,
            "seconds": elapsed,
            "expansions": problem.expansions,
            "solution_length": solution_length,
        }
        results.append(result)
        solution_text = (
            f", {solution_length} moves" if solution_length is not None else ""
        )
        print(
            f"{name}: {status}{solution_text}; "
            f"{elapsed:.4f} seconds; {problem.expansions} expansions"
        )

    return results


def compare_agents(initial_state=None, max_expansions=MAX_EXPANSIONS,
                   run_count=RUN_COUNT, csv_path=None, csv_mode="a",
                   deal_factory=None):
    """Run the complete agent comparison repeatedly and write CSV rows."""
    if run_count < 1:
        raise ValueError("run_count must be at least 1")
    if deal_factory is None and initial_state is None:
        raise ValueError(
            "Provide an initial state or a deal_factory that creates one"
        )

    if csv_path is None:
        output_path = Path(__file__).with_name(CSV_RESULTS_FILE)
    else:
        output_path = Path(csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "run_number",
        "beam_width",
        "expansion_cap",
        "agent",
        "status",
        "solution_moves",
        "runtime_seconds",
        "expansions",
    )
    write_header = csv_mode == "w" or (
        csv_mode == "a"
        and (not output_path.exists() or output_path.stat().st_size == 0)
    )

    all_results = []
    with output_path.open(csv_mode, newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for run_number in range(1, run_count + 1):
            print(f"\n=== Comparison run {run_number} of {run_count} ===")
            run_initial_state = (
                deal_factory() if deal_factory is not None
                else initial_state
            )
            run_results = compare_agents_once(run_initial_state, max_expansions)

            for result in run_results:
                row = {
                    "run_number": run_number,
                    "beam_width": BEAM_WIDTH,
                    "expansion_cap": max_expansions,
                    "agent": result["agent"],
                    "status": result["status"],
                    "solution_moves": result["solution_length"]
                    if result["solution_length"] is not None else "",
                    "runtime_seconds": f"{result['seconds']:.6f}",
                    "expansions": result["expansions"],
                }
                writer.writerow(row)
                all_results.append(row)
            csv_file.flush()

    print(f"\nResults written to {output_path}")
    return all_results
