"""Ordered fallback with no replay once observable output has started."""
import copy
import threading
from core.providers.llm.base import LLMProviderBase

class ProviderChain(LLMProviderBase):
    def __init__(self, providers):
        from core.utils.llm import create_instance
        self.providers = [create_instance("openai", {**p, "max_retries": 0}) for p in providers]

    def response(self, session_id, dialogue, **kwargs):
        return ChainCall(self.providers, "response", session_id, dialogue, kwargs)

    def response_with_functions(self, session_id, dialogue, functions=None, **kwargs):
        return ChainCall(self.providers, "response_with_functions", session_id, dialogue,
                         {**kwargs, "functions": functions})

class ChainCall:
    def __init__(self, providers, method, session, dialogue, kwargs):
        self.providers, self.method = providers, method
        self.session, self.dialogue, self.kwargs = session, dialogue, kwargs
        self.cancelled = threading.Event()
        self.current = None

    def hang_up(self):
        self.cancelled.set()
        if self.current is not None and hasattr(self.current, "hang_up"):
            self.current.hang_up()

    def __iter__(self):
        for provider in self.providers:
            if self.cancelled.is_set():
                return
            started = False
            try:
                self.current = getattr(provider, self.method)(self.session, copy.deepcopy(self.dialogue), **self.kwargs)
                if self.cancelled.is_set():
                    self.hang_up()
                    return
                for part in self.current:
                    if self.cancelled.is_set():
                        return
                    visible = any(part) if isinstance(part, tuple) else bool(part)
                    if visible:
                        started = True
                        yield part
                if started:
                    return
            except Exception:
                if self.cancelled.is_set():
                    return
                if started:
                    raise RuntimeError("AI stream interrupted after output started") from None
            finally:
                self.current = None
        raise RuntimeError("All configured AI providers failed before output")
