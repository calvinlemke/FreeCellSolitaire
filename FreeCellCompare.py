import heapq
import itertools
import time
from collections import deque

from aima.search import Node, Problem


SUITS = ("Hearts", "Diamonds", "Clubs", "Spades")
MAX_EXPANSIONS = 200000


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
    def heuristic_based_on_evaluate_state(state):
        columns, foundations, free_cells = state
        value = 0

        # Cards being in foundation is good
        cards_in_foundation = 0
        for _, foundation in enumerate(foundations):
            if not foundation:
                continue
            else:
                for _ in foundation:
                    cards_in_foundation += 1

        # Low rank cards being buried under higher rank cards is bad
        for column in columns:
            for index in range(len(column) - 1):
                rank = int(column[index][0])
                if any(
                    rank < int(card[0]) for card in column[index + 1:]
                ):
                    value += 1

        # Cards in free cells is bad but not that bad
        for cell in free_cells:
            if cell is not None:
                value += .5

        return value

    @staticmethod
    def evaluate_state(state):
        """Return the FreeCell evaluation score; higher values are preferred."""
        columns, foundations, free_cells = state
        evaluation = 0

        for suit_index, foundation in enumerate(foundations):
            if not foundation:
                continue
            for other_index, other_foundation in enumerate(foundations):
                if (suit_index != other_index and other_foundation
                        and abs(len(foundation) - len(other_foundation)) <= 1):
                    evaluation += 1

        for column in columns:
            points_to_add = 0
            loop_count = 1
            for index in range(len(column) - 1):
                rank1, suit1 = column[index]
                rank2, suit2 = column[index + 1]
                if (int(rank1) + 1 == int(rank2)
                        and FreeCellProblem._color(suit1)
                        != FreeCellProblem._color(suit2)):
                    points_to_add += 0.5 / loop_count
                    loop_count += 1
                else:
                    break
            evaluation += points_to_add

        foundation_ranks = [len(foundation) for foundation in foundations]
        for cell in free_cells:
            if cell is None:
                evaluation += 1
                continue

            rank = int(cell[0])
            for foundation_rank in foundation_ranks:
                if rank < foundation_rank + 3:
                    evaluation += 0.5
                if rank < foundation_rank + 6:
                    evaluation += 0.125

        return evaluation

    @staticmethod
    def evaluate_foundation_progress(state):
        """Prefer states with more cards already placed in foundations."""
        _, foundations, _ = state
        return sum(len(foundation) for foundation in foundations)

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
        return 52 - sum(len(pile) for pile in state[1])

    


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


def best_first_search(problem, score):
    """Best-first graph search with indexed frontier state lookup."""
    next_order = itertools.count()
    first_node = Node(problem.initial)
    first_score = score(first_node)
    frontier = [(first_score, next(next_order), first_node)]
    frontier_nodes = {first_node.state: first_node}
    frontier_scores = {first_node.state: first_score}
    explored = set()

    while frontier:
        current_score, _, node = heapq.heappop(frontier)
        if frontier_nodes.get(node.state) is not node:
            continue

        del frontier_nodes[node.state]
        del frontier_scores[node.state]
        if problem.goal_test(node.state):
            return node
        explored.add(node.state)

        for child in node.expand(problem):
            if child.state in explored:
                continue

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


def compare_agents(initial_state, max_expansions=MAX_EXPANSIONS):
    """Compare search strategies and heuristic variants on one deal."""
    heuristics = (
        ("H1 foundation remaining", FreeCellProblem.heuristic),
        (
            "H2 tableau/free-cell score",
            lambda state: -FreeCellProblem.evaluate_tableau_and_free_cells(
                state
            ),
        ),
        (
            "H3 user evaluation",
            lambda state: -FreeCellProblem.evaluate_state(state),
        ),
        (
            "H4 foundation/burial/free-cell score",
            lambda state: -FreeCellProblem.heuristic_based_on_evaluate_state(
                state
            ),
        ),
    )
    searches = [
        ("Breadth-first", breadth_first_search),
        ("Depth-first", depth_first_search),
    ]

    for heuristic_name, heuristic in heuristics:
        searches.append((
            f"Greedy {heuristic_name}",
            lambda problem, heuristic=heuristic: best_first_search(
                problem, lambda node: heuristic(node.state)
            ),
        ))

    for heuristic_name, heuristic in heuristics:
        searches.append((
            f"A* {heuristic_name}",
            lambda problem, heuristic=heuristic: best_first_search(
                problem,
                lambda node: (
                    node.path_cost + heuristic(node.state),
                    -FreeCellProblem.evaluate_state(node.state),
                ),
            ),
        ))

    results = []

    print(f"\nAgent comparison (maximum expansions: {max_expansions})")
    for name, search in searches:
        problem = FreeCellProblem(initial_state, max_expansions)
        start = time.perf_counter()
        try:
            solution_node = search(problem)
            status = "SOLVED" if solution_node is not None else "no solution"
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
            f"{elapsed:.6f} seconds; {problem.expansions} expansions"
        )

    return results
