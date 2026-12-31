from core.utils.provider_loader import load_provider


def create_instance(class_name, *args, **kwargs):
    if args and args[0].get("providers"):
        from core.providers.llm.chain import ProviderChain
        return ProviderChain(args[0]["providers"])
    return load_provider("llm", class_name, "LLMProvider", "LLM", True)(*args, **kwargs)
