"""The window of `SLM.step` (slm.model): what the tokens read so far, a token a call, leave for a later token to attend to or
point at, kept in the state of `SLM.init_state` (its entries "kv", "deep", "place" and "spot" are this module's: `Window.fresh`
makes them, `Window.stale` tells a saved state of an older layout; the state stays a dict of tensors, lists and numbers, as
`chat.py` saves it).

The invariant every buffer keeps: the token read at position `pos` stands in slot n = pos % chunk + chunk * (pos >= chunk),
the chunk before in the first half, the chunk being read in the second (until the first chunk ends, the first half holds
it). When a chunk ends with both halves full, the second half moves to the first (`Window.slide`). Moved out of `SLM.step`
on 20 November (docs/reviews/2026-11-20-cleanup-astra.md, item 3): the same operations, in the same order."""
import torch


class Window:
    """`SLM.step`'s window for one call, one token a stream. What a token leaves for later ones is computed once and kept in
    the state: each block's keys|values, (B, passes, g, 2 * chunk, 2 * hd), and with `point` the prelude's state and its key
    for being pointed at, (B, 2 * chunk, .). Each is one tensor, made at the first token and filled in place, a token a slot
    (`held`, `kept`).

    A block before the loop or after it keeps one pass, a loop block the first `max_loops`. With a `cap` above `max_loops`
    there is one more pass of keys|values: what a stopped token shows every pass after the first `max_loops`, which is the
    same for all of them (they share a pass vector). The few tokens that ran such passes showed them something else, pass by
    pass: those keys|values are kept apart (`st["deep"]`: pass -> the streams, the slot and each block's keys|values) and laid
    over the others when a later token runs that pass. A hundred passes of every token of every stream would be 26 MB a
    stream.

    The passes a stream did not run show its frozen state: `ran` counts the passes filed, and once everyone has stopped
    `unfiled` gives the others, whose keys|values `SLM.step` makes and `fill` files."""

    @staticmethod
    def fresh(blocks):
        """The window's entries of a new state (`SLM.init_state`), for `blocks` blocks: "kv", each block's keys|values, made
        at the first token; "deep", "place" and "spot" are added when first needed."""
        return {"kv": [None] * blocks}

    @staticmethod
    def stale(st):
        """A saved state of the layout before 16 November 2026 (a block's keys|values a list, a pass each): it cannot be
        carried on (`chat.py`'s /load)."""
        return any(isinstance(kv, list) for kv in st["kv"])

    def __init__(self, st, B, C, D, top, first, loops, device, L=1):
        """st: the state; B: the streams; C: the chunk; D: `max_loops`; top: the most passes a token can take; first, loops:
        the number of the first loop block among the blocks, and how many there are; device: the tokens'. L: the tokens of
        this call a stream, in slots n..n+L-1 of one chunk (`SLM.prefill`'s run: `run`, `kept`, `rest`, `slide`); else one."""
        self.st, self.kv, self.deep = st, st["kv"], st.setdefault("deep", {})
        self.B, self.C, self.D, self.top, self.first, self.loops, self.L = B, C, D, top, first, loops, L
        self.n = st["pos"] % C + C * (st["pos"] >= C)  # the slot of this token: after the n the window holds
        self.filed = torch.zeros(B, dtype=torch.long, device=device)  # how many of a stream's passes have their keys|values in the window

    def _made(self, b, new):
        """Block b's keys|values, made at the first token (a block before the loop or after it keeps one pass)."""
        kv, first, D = self.kv, self.first, self.D
        if kv[b] is None:
            kv[b] = new.new_zeros(self.B, 1 if b < first or b >= first + self.loops else min(self.top, D + 1), new.shape[1], 2 * self.C, new.shape[-1])
        return kv[b]

    def held(self, b, r, active=None, some=None):
        """For `Block.step`: block b's window on pass r, with this token filed in it. active (B, 1): the streams that run the
        pass (read on a pass after the first D); some: the streams `new` is of, when not all of them (`few`)."""
        kv, deep, B, C, D, first, n = self.kv, self.deep, self.B, self.C, self.D, self.first, self.n

        def add(new):
            self._made(b, new)
            if r < D:
                if some is None:
                    kv[b][:, r, :, n] = new[:, :, 0]
                    return kv[b][:, r, :, :n + 1].to(new.dtype)
                kv[b][:, r, :, n].index_copy_(0, some, new[:, :, 0].to(kv[b].dtype))
                return kv[b][:, r, :, :n + 1].index_select(0, some).to(new.dtype)
            if some is None:
                win = kv[b][:, D, :, :n + 1].clone().to(new.dtype)  # a pass after the first D: what stopped tokens show it (a copy) ...
                for rows, slot, mine in deep.get(r, ()):            # ... the earlier tokens that ran it themselves ...
                    if slot < n:
                        win[rows, :, slot] = mine[b - first].to(new.dtype)
            else:  # the same for these streams alone: a stream of an earlier token stands at `where` among them, or not at all
                win = kv[b][:, D, :, :n + 1].index_select(0, some).to(new.dtype)
                where = some.new_full((B,), -1).index_copy_(0, some, torch.arange(len(some), device=some.device))
                for rows, slot, mine in deep.get(r, ()):
                    if slot < n and (where[rows] >= 0).any():
                        win[where[rows][where[rows] >= 0], :, slot] = mine[b - first][where[rows] >= 0].to(new.dtype)
            win[:, :, n] = new[:, :, 0]                         # ... and this one
            if b == first:
                deep.setdefault(r, []).append((active[:, 0].nonzero()[:, 0] if some is None else some, n, []))  # (`some` are those streams)
            deep[r][-1][2].append(new[:, :, 0] if some is not None else new[deep[r][-1][0], :, 0])
            return win
        return add

    def run(self, b):
        """`held` for `SLM.prefill`'s run of L tokens a stream, pass 0 of every stream: block b's window with their
        keys|values (B, g, L, 2 * hd) filed in slots n..n+L-1, (B, g, n + L, 2 * hd)."""
        n, L = self.n, self.L

        def add(new):
            kv = self._made(b, new)
            kv[:, 0, :, n:n + L] = new
            return kv[:, 0, :, :n + L].to(new.dtype)
        return add

    def rest(self, b, new):
        """`fill` for `SLM.prefill`'s run, which ran pass 0 alone: loop block b's keys|values of every other pass of every
        stream, (B, passes - 1, g, L, 2 * hd), filed in the run's slots."""
        self.kv[b][:, 1:, :, self.n:self.n + self.L] = new.to(self.kv[b].dtype)

    def kept(self, name, new):
        """`held` for one vector a token, (B, L, .), kept as st[name]: -> the window's, (B, n + L, .)."""
        st, n, L = self.st, self.n, self.L
        if st.get(name) is None:
            st[name] = new.new_zeros(self.B, 2 * self.C, new.shape[-1])
        st[name][:, n:n + L] = new
        return st[name][:, :n + L]

    def ran(self, r, some=None):
        """The loop blocks have filed pass r for the streams `some` (all of them where None)."""
        if some is None:
            self.filed.fill_(min(r + 1, self.D))
        elif r < self.D:
            self.filed[some] = r + 1

    def unfiled(self):
        """The passes of this token's slot that no stream filed: -> (streams, passes), for `fill`."""
        return (torch.arange(self.kv[self.first].shape[1], device=self.filed.device) >= self.filed[:, None]).nonzero(as_tuple=True)

    def fill(self, b, row, left, new):
        """Loop block b's keys|values for the passes `unfiled` gave, (len(row), g, 1, 2 * hd), filed in this token's slot."""
        self.kv[b][:, :, :, self.n][row, left] = new[:, :, 0].to(self.kv[b].dtype)

    def slide(self):
        """At a chunk's end: when both halves are full, the chunk just read is the chunk before from here on."""
        C, deep = self.C, self.deep
        if self.n + self.L == 2 * C:
            for w in (*self.kv, self.st.get("place"), self.st.get("spot")):
                if w is not None:
                    w[..., :C, :] = w[..., C:, :]
            for r in list(deep):  # ... and the tokens that ran later passes go with it, or out of the window
                deep[r] = [(rows, slot - C, mine) for rows, slot, mine in deep[r] if slot >= C]
                if not deep[r]:
                    del deep[r]
