from collections import deque
import numpy as np
from math import comb

from pacman_module.game import Agent, Directions
from pacman_module.util import manhattanDistance


# Dictionary used to access the possible movement
DELTAS = {
    Directions.EAST: (1, 0),
    Directions.WEST: (-1, 0),
    Directions.NORTH: (0, 1),
    Directions.SOUTH: (0, -1),
}


class BeliefStateAgent(Agent):

    def __init__(self, ghost):
        super().__init__()
        self.ghost = ghost

    def transition_matrix(self, walls, pacman_pos):
        """
        Constructs the transition matrix T of shape [W, H, W, H].
        T_t = P(X_t | X_{t-1})

        Definition:
            T[x, y, nx, ny] = P(X_t = (nx, ny) | X_{t-1} = (x, y))

        The matrix is filled by enumerating all non-wall cells and
        querying the transition distribution returned by
        `get_transition_distribution`.

        Arguments:
            walls: The W x H grid of walls.
            position: The current position of Pacman.

        Returns:
            The W x H x W x H transition matrix T_t. The element (i, j, k, l)
            of T_t is the probability P(X_t = (k, l) | X_{t-1} = (i, j)) for
            the ghost to move from (i, j) to (k, l).
        """
        W, H = walls.width, walls.height
        T = np.zeros((W, H, W, H), dtype=float)

        for x in range(W):
            for y in range(H):
                if walls[x][y]:
                    continue

                positions, probs = self.get_transition_distribution(
                    walls,
                    pacman_pos,
                    (x, y),
                )

                for (nx, ny), proba in zip(positions, probs):
                    T[x, y, nx, ny] = proba

        return T

    def get_transition_distribution(self, walls, pacman_pos, assump_ghost_pos):
        """
        Called in Transistion Matrix.
        From (x, y), gives the probabilities that the
        ghost moves to each (nx, ny) depending on its personality.

        Arguments:
        walls: Grid of walls.
        pacman_pos: Pac-Man’s current position.
        ghost_pos_before: Ghost position at time t−1.

        Returns:
        positions: List of valid successor coordinates.
        probs:     Normalized probability of each listed successor.
        """
        W, H = walls.width, walls.height
        ghost_pos_before_x, ghost_pos_before_y = assump_ghost_pos

        dist_before = manhattanDistance(assump_ghost_pos, pacman_pos)

        potential_positions = []

        # Iterate through all possible moves
        for dx, dy in DELTAS.values():

            nx = ghost_pos_before_x + dx
            ny = ghost_pos_before_y + dy
            if (0 <= nx < W and 0 <= ny < H) and not walls[nx][ny]:
                potential_positions.append((nx, ny))

        weights = []
        for nx, ny in potential_positions:
            dist_after = manhattanDistance((nx, ny), pacman_pos)

            # Weight defined based on the ghost's fear attribute
            if self.ghost == "afraid":
                if dist_after > dist_before:
                    w = 2.0
                else:
                    # Not 0.0
                    # => avoids error when creating probabilities

                    # We retain the possibility of movement,
                    # even if it is unlikely.

                    # Avoid extrem proba transition between
                    # adjacent positions
                    w = 1.0
            elif self.ghost == "terrified":
                if dist_after > dist_before:
                    w = 8.0
                else:
                    w = 1.0
            else:
                w = 1.0

            weights.append(w)

        # Probability generation
        Z = sum(weights)
        probs = []

        if Z == 0:
            prob_each = 1.0 / len(potential_positions)
            probs = [prob_each] * len(potential_positions)
        else:
            for w in weights:
                probs.append(w / Z)

        return potential_positions, probs

    def observation_matrix(self, walls, evidence, pacman_pos):
        """
        Build the observation matrix O_t.
        If the ghost is in O(x, y), it containt the probability
        of observing the noisy distance e_t
        if the ghost was actually in (x, y).

        The closer evidence is to the true distance,
        the higher the probability O[x, y].

        O_t = P(e_t | X_t)

        Arguments:
            walls: The W x H grid of walls.
            evidence: A noisy ghost distance evidence e_t.
            position: The current position of Pacman.

        Returns:
            The W x H observation matrix O_t.

        Note: It is part of the sensor matrix: Observation
        matrix at time t
        """

        n = 4
        p = 0.5

        def p_z(k):
            return comb(n, k) * (p**k) * ((1.0 - p) ** (n - k))

        # Dict: noise_prob[k] = P(|noise| = k), for k in {0,1,2}
        noise_prob = {
            0: p_z(2),  # Probability of having noise == 0
            1: p_z(1),  # Probability of having noise == +-1
            2: p_z(0),  # Probability of having noise == +-2
        }

        W, H = walls.width, walls.height
        O_t = np.zeros((W, H), dtype=float)

        for x in range(W):
            for y in range(H):
                if walls[x][y]:
                    continue

                dist = manhattanDistance((x, y), pacman_pos)
                k = abs(evidence - dist)

                if 0 <= k <= 2:
                    O_t[x, y] = noise_prob[k]

        return O_t

    def update(self, walls, b_t_before, evidence, pacman_position):
        """
        Applies the Bayes filter and returns the new belief matrix b_t
        given a noisy ghost distance evidence e_t and the current Pacman
        position.

        Logic:
            1)  Σ T[i, j, x, y] x b_before(i, j) = marginalization for each X_t
            2)  O[x, y] x Σ T[i, j, x, y] x b_before(i, j) = update
            3) b_t(x, y) ∝ update = Normalization


        Arguments:
            walls: The W x H grid of walls.
            belief: The belief state for the previous ghost position b_{t-1}.
            evidence: A noisy ghost distance evidence e_t.
            position: The current position of Pacman.

        Returns:
            The updated ghost belief state b_t as a W x H matrix.
        """

        T = self.transition_matrix(walls, pacman_position)
        O = self.observation_matrix(walls, evidence, pacman_position)

        W, H = walls.width, walls.height

        b_t = np.zeros((W, H), dtype=float)

        # update: O[x, y] x  Σ prediction
        for x in range(W):
            for y in range(H):
                if walls[x][y]:
                    continue

                # marginalization:  Σ T[i, j, x, y] x b_before(i, j)
                for nx in range(W):
                    for ny in range(H):
                        # Zero propagation
                        b_t[nx, ny] += T[x, y, nx, ny] * b_t_before[x, y]

        b_t = b_t * O

        # Normalization: output ∝ update
        Z = np.sum(b_t)
        if Z > 0:
            b_t /= Z
        else:
            b_t = np.ones((W, H), dtype=float)
            b_t /= np.sum(b_t)

        return b_t

    def get_action(self, state):
        """Updates the previous belief states given the current state.

        ! DO NOT MODIFY !

        Arguments:
            state: a game state. See API or class `pacman.GameState`.

        Returns:
            The list of updated belief states.
        """

        walls = state.getWalls()
        beliefs = state.getGhostBeliefStates()
        eaten = state.getGhostEaten()
        evidences = state.getGhostNoisyDistances()
        position = state.getPacmanPosition()

        new_beliefs = [None] * len(beliefs)

        for i in range(len(beliefs)):
            if eaten[i]:
                new_beliefs[i] = np.zeros_like(beliefs[i])
            else:
                new_beliefs[i] = self.update(
                    walls,
                    beliefs[i],
                    evidences[i],
                    position,
                )

        return new_beliefs


class PacmanAgent(Agent):

    def __init__(self):
        super().__init__()
        self.bfs_cooldown = 0

    def _get_action(self, walls, beliefs, eaten, pacman_pos):
        """
        Core decision function controlling Pac-Man’s chase behavior.

        Logic:
            1. Identify, for each ghost, the cell with
            maximum probability (tie-broken by proximity
            to Pac-Man).
            2. Select the closest of these
            estimated ghost positions.
            3. Choose the action using a hybrid strategy:
            If the BFS distance significantly exceeds
            the Manhattan distance, switch to BFS for
            a few steps to break potential loops.
            Otherwise, use the greedy approach.
            4. Return the action selected by
            this decision process.

        Arguments:
            walls: The W x H grid of walls.
            beliefs: The list of current ghost belief states.
            eaten: A list of booleans indicating which
            ghosts have been eaten.
            position: The current position of Pacman.

        Returns:
            A legal move as defined in `game.Directions`.
        """
        # All ghosts have been eaten -> nothing left to hunt
        if all(eaten):
            return Directions.STOP

        # Each nearest probability for each ghost is stock in this list
        candidate_positions = []
        for i, belief in enumerate(beliefs):
            if eaten[i]:
                continue

            ghost_pos = self.estimate_ghost_position(belief, pacman_pos)
            candidate_positions.append(ghost_pos)

        # Here we oeak the nearest from Pac-man
        best_candidate = None
        best_candidate_dist = None
        for ghost_pos in candidate_positions:
            dist = manhattanDistance(pacman_pos, ghost_pos)

            if best_candidate_dist is None or dist < best_candidate_dist:
                best_candidate_dist = dist
                best_candidate = ghost_pos

        best_ghost_position = best_candidate

        # In the event that the Bayesian filter has not detected any ghost
        # ==> highly unlikely
        if best_ghost_position == pacman_pos:
            return Directions.STOP

        legal_actions = self.get_legal_actions(walls, pacman_pos)

        # If pacman is stuck between walls
        # ==> Normally impossible
        if len(legal_actions) == 0:
            return Directions.STOP

        best_action = None

        manah_dist = manhattanDistance(pacman_pos, best_ghost_position)
        _, maze_dist = self.BFS(walls, pacman_pos, best_ghost_position)

        relativ_dist = abs(maze_dist - manah_dist)
        if (relativ_dist > 0.1 * manah_dist) and self.bfs_cooldown == 0:
            self.bfs_cooldown = 5

        if self.bfs_cooldown != 0:
            best_action, _ = self.BFS(walls, pacman_pos, best_ghost_position)
            if self.bfs_cooldown > 0:
                self.bfs_cooldown -= 1
        else:
            best_action = self.greedy(
                legal_actions, pacman_pos, best_ghost_position, manah_dist
            )

        return best_action

    def greedy(self, legal_actions, pac_pos, bg_pos, current_dist):
        """
        Calculates a score for each possible Pac-Man
        action according to local greedy logic.

        Arguments:
        legal_actions: list of possible actions for Pac-Man.
        pac_pos:    Pac-Man's current coordinates (x, y).
        bg_pos: estimated position of the target ghost.

        Return:
        The action with the highest score after evaluation.
        """
        scores = [0] * len(legal_actions)
        legal_actions = list(zip(legal_actions, scores))

        px, py = pac_pos
        (gx, gy) = bg_pos
        dx = abs(px - gx)
        dy = abs(py - gy)

        # Select the axe to reduce
        target_axe = (None, 0)
        if dx < dy:
            target_axe = ("y", abs(dy))
        else:
            target_axe = ("x", abs(dx))

        for i, (action, score) in enumerate(legal_actions):
            (nx, ny) = DELTAS.get(action)

            new_dx = abs(px + nx - gx)
            new_dy = abs(py + ny - gy)

            # Prioritized movements that reduce the distance
            # of the longest axis
            new_dist = manhattanDistance((px + nx, py + ny), bg_pos)

            if new_dist < current_dist:
                score += 50

            if target_axe[0] == "y":
                if new_dy < target_axe[1]:
                    score += 20
            if target_axe[0] == "x":
                if new_dx < target_axe[1]:
                    score += 20

            legal_actions[i] = (action, score)

        # Peak the action with the best score
        b_a = None
        b_s = 0
        for action in legal_actions:
            an_action, a_score = action
            if (b_a is None and b_s == 0) or a_score > b_s:
                b_s = a_score
                b_a = an_action

        return b_a

    def BFS(self, walls, pacman_pos, ghost_pos):
        """
        Arguments:
        walls: grid of walls (unpassable objects).
        pacman_pos:  Pac-Man's initial position (x, y).
        ghost_pos:   Ghost's target position (x, y).

        Return:
        The first action of the shortest path,
        and the current distance to reach pacman
        or Directions.STOP if no valid path exists.
        """
        dist = 0

        if pacman_pos == ghost_pos:
            return Directions.STOP, dist

        W, H = walls.width, walls.height

        fringe = deque([(pacman_pos, dist)])
        ancestor = {pacman_pos: None}
        visited = {pacman_pos}

        while fringe:
            (x, y), dist = fringe.popleft()

            for action, (dx, dy) in DELTAS.items():
                nx = x + dx
                ny = y + dy

                if not (0 <= nx < W and 0 <= ny < H):
                    continue
                if walls[nx][ny]:
                    continue
                if (nx, ny) in visited:
                    continue

                ancestor[(nx, ny)] = ((x, y), action)
                new_dist = dist + 1

                if (nx, ny) == ghost_pos:
                    first_action = ancestor[(nx, ny)][1]
                    cur = ancestor[(nx, ny)][0]

                    while cur != pacman_pos:
                        parent, a = ancestor[cur]
                        first_action = a
                        cur = parent

                    return first_action, new_dist

                visited.add((nx, ny))
                fringe.append(((nx, ny), new_dist))

        return Directions.STOP, -1

    def get_legal_actions(self, walls, pacman_pos):
        """
        Returns all valid moves Pac-Man may perform
        from his current
        position, excluding the 'STOP' action.

        A move is legal if:
            - It stays inside grid bounds.
            - It does not collide with a wall.

        Note: Pac-man isn't allow to stay still:
         This could increase the time required
         to catch a ghost, which would reduce our score.

         Arguments:
            walls: Grid of walls.
            pacman_pos: Current position of Pac-Man.

        Returns:
            A list of legal actions.
        """
        W, H = walls.width, walls.height
        pac_pos_x, pac_pos_y = pacman_pos

        legal_actions = []
        for action, (dx, dy) in DELTAS.items():

            nx, ny = pac_pos_x + dx, pac_pos_y + dy
            if (0 <= nx < W and 0 <= ny < H) and not walls[nx][ny]:
                legal_actions.append(action)

        return legal_actions

    def estimate_ghost_position(self, belief, pacman_pos):
        """
        For a ghost:
            1. We look for the maximum probability
            in the given belief.

            2. Among these positions, we keep
            the one closest to Pac-Man
            in Manhattan distance if multiple
            cells are found.

            3. We ignore the walls.

        Arguments:
            belief: 2D probability matrix for the ghost.
            pacman_pos: Pac-Man’s current position.

        Returns:
            The estimated ghost position (x, y).
        """
        max_prob_list = []
        max_prob = np.max(belief)

        # If the filter finds nothing, pacman stays where he is
        if max_prob == np.min(belief):
            return pacman_pos

        for x, row in enumerate(belief):
            for y, item in enumerate(row):
                if item == max_prob:
                    max_prob_list.append((x, y))

        best_pos = None
        best_dist = None

        # If we found several max position
        for item in max_prob_list:
            dist = manhattanDistance(pacman_pos, item)

            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_pos = item

        return best_pos

    def get_action(self, state):
        """
        ! DO NOT MODIFY !
        """
        return self._get_action(
            state.getWalls(),
            state.getGhostBeliefStates(),
            state.getGhostEaten(),
            state.getPacmanPosition(),
        )
