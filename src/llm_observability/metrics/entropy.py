import math
from dataclasses import dataclass

from llm_observability.domain.events import StreamContext, TokenEvent

MAX_PERPLEXITY_EXPONENT = 700.0


@dataclass(slots=True)
class EntropyState:
    entropy_sum: float = 0.0
    entropy_count: int = 0
    max_entropy: float = 0.0
    surprisal_sum: float = 0.0
    surprisal_count: int = 0
    top_k_mass_sum: float = 0.0
    top_k_mass_count: int = 0


class EntropyMetric:
    name = "entropy"

    def create_state(self) -> EntropyState:
        return EntropyState()

    def on_token(
        self,
        event: TokenEvent,
        context: StreamContext,
        state: EntropyState,
    ) -> dict[str, float]:
        if event.logprob is None:
            return {}
        values: dict[str, float] = {}
        chosen_logprob = event.logprob.logprob
        if math.isfinite(chosen_logprob):
            surprisal = -chosen_logprob if chosen_logprob < 0.0 else 0.0
            state.surprisal_sum += surprisal
            state.surprisal_count += 1
            values["surprisal"] = surprisal

        top_logprobs = event.logprob.top_logprobs
        if top_logprobs:
            entropy = 0.0
            mass = 0.0
            has_finite = False
            for candidate in top_logprobs:
                lp = candidate.logprob
                if not math.isfinite(lp):
                    continue
                has_finite = True
                if lp >= 0.0:
                    p = 1.0
                else:
                    p = math.exp(lp)
                    entropy -= p * lp
                mass += p
            if has_finite:
                clamped_mass = min(mass, 1.0)
                state.entropy_sum += entropy
                state.max_entropy = (
                    entropy if state.entropy_count == 0 else max(state.max_entropy, entropy)
                )
                state.entropy_count += 1
                state.top_k_mass_sum += clamped_mass
                state.top_k_mass_count += 1
                values["entropy"] = entropy
                values["top_k_mass"] = clamped_mass

        return values

    def finalize(
        self,
        context: StreamContext,
        state: EntropyState,
    ) -> dict[str, float]:
        values: dict[str, float] = {}
        if state.entropy_count > 0:
            values["mean_entropy"] = state.entropy_sum / state.entropy_count
            values["max_entropy"] = state.max_entropy
        if state.top_k_mass_count > 0:
            values["mean_top_k_mass"] = state.top_k_mass_sum / state.top_k_mass_count
        if state.surprisal_count > 0:
            mean_surprisal = state.surprisal_sum / state.surprisal_count
            values["mean_surprisal"] = mean_surprisal
            values["perplexity"] = math.exp(min(mean_surprisal, MAX_PERPLEXITY_EXPONENT))
        return values
