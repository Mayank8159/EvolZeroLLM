import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import load_settings
from app.mind.brain import AgentEngine
from app.mind.llm import make_llm, LLMError
from app.mind.memory import make_memory
from app.world.adapter import WorldAdapter


def bar(v: float) -> str:
    n = max(0, min(10, round(v * 10)))
    return "#" * n + "." * (10 - n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the EvolZero mind locally")
    parser.add_argument("--ticks", type=int, default=12)
    parser.add_argument("--provider", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--state", default=None)
    parser.add_argument("--meta", default=None)
    parser.add_argument("--chat", default=None)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if args.api_key:
        os.environ["LLM_API_KEY"] = args.api_key
    if args.model:
        os.environ["LLM_MODEL"] = args.model
    if args.state:
        os.environ["STATE_PATH"] = args.state

    settings = load_settings()
    engine = AgentEngine(
        store=make_memory(settings),
        llm=make_llm(settings),
        world=WorldAdapter(args.meta or settings.world_meta_path),
        name=settings.agent_name,
    )

    print("=" * 72)
    print(f" EVOLZERO MIND SIM  |  agent={engine.name}  provider={settings.provider} ({settings.model})")
    print("=" * 72)

    if args.reset:
        engine.reset()
        print("[reset] state wiped")

    try:
        for _ in range(args.ticks):
            r = engine.tick()
            e = r["emotion"]
            print(f"\n-- TICK {r['tick']} @ ({r['position']['x']:.0f},{r['position']['z']:.0f}) "
                  f"[{r['zone']}] mood={e['mood'].upper()} P={e['pleasure']:+.2f} A={e['arousal']:+.2f} D={e['dominance']:+.2f}")
            n = r["needs"]
            print(f"   hunger [{bar(n['hunger'])}]  energy [{bar(n['energy'])}]  social [{bar(n['social'])}]")
            print(f"   thought : {r['thought']}")
            if r["speech"]:
                print(f'   says    : "{r["speech"]}"')
            if "reward" in r:
                print(f"   reward  : {r['reward']:+.3f}  (rl_updates={r.get('rl', {}).get('n_updates', 0)} eps={r.get('rl', {}).get('epsilon', 0):.3f})")
            if r["outcome_events"] or r["need_events"]:
                print(f"   events  : {', '.join(r['outcome_events'] + r['need_events'])}")
    except LLMError as exc:
        print(f"\n[!] provider error: {exc}")
        print("    set LLM_API_KEY or use --provider mock")
        sys.exit(1)

    if args.chat:
        print("\n" + "-" * 72)
        result = engine.chat(args.chat)
        print(f'YOU > {args.chat}')
        print(f'{engine.name.upper()} > {result["reply"]}  (mood={result["emotion"]["mood"]})')

    print("\n" + "=" * 72)
    print("final state:")
    for k, v in engine.state().items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
