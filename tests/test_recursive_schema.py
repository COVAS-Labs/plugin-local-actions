"""Native and Python coverage for executable recursive tool schemas."""
import json
from time import perf_counter
from types import SimpleNamespace

import pytest

from test_v31 import ROOT, offer, runtime


def typed(kind, **kwargs):
    return {"type": kind, **kwargs}


@pytest.fixture(scope="module")
def native():
    import sys

    sys.path.insert(0, str(ROOT))
    try:
        from router_runtime.native import NativeBridge

        model = ROOT / "model/model-q4_k_m.gguf"
        adapters = {
            "adapter_path": model.with_name("router-adapter.gguf"),
            "response_adapter_path": model.with_name("response-adapter.gguf"),
            "qa_adapter_path": model.with_name("qa-adapter.gguf"),
            "event_adapter_path": model.with_name("event-adapter.gguf"),
        }
        if not all(path.is_file() for path in (model, *adapters.values())) or not any((ROOT / "native").glob("*router_bridge*")):
            pytest.skip("Staged Qwen and native bridge required")
        bridge = NativeBridge(model, ROOT / "native", threads=2, n_gpu_layers=0, device="cpu", **adapters)
        try:
            yield bridge
        finally:
            bridge.close()
    finally:
        sys.path.remove(str(ROOT))


def roundtrip(codec, bridge, tool, args):
    offered = codec.schemas([tool])
    name = next(iter(offered))
    decision = {"name": name, "arguments": args}
    output = codec.encode(decision, offered, codec.DEFAULT)
    grammar = bridge.compile([tool], codec.DEFAULT)
    assert bridge.allows(grammar, output), output
    assert codec.parse(output, offered, codec.DEFAULT) == decision
    assert codec.is_valid_value(args, offered[name])
    return output


def test_native_inventory(runtime, native):
    path = ROOT.parent / "historical/full_catalog_lookup/inventory.json"
    if not path.is_file():
        pytest.skip("Repository catalog required")
    inventory = json.loads(path.read_text())["actions"]
    tools = [{"function": {"name": name, "parameters": action["schema"]}}
             for name, action in inventory.items()]
    start = perf_counter()
    grammar = native.compile(tools, runtime.codec.DEFAULT)
    elapsed = (perf_counter() - start) * 1000
    print(f"{len(tools)} catalog tools through native compiler in {elapsed:.3f} ms")
    assert len(tools) == 70
    offered = runtime.codec.schemas(tools)
    assert {name for name, spec in offered.items() if runtime.codec.view(name, spec) is None} == {
        "textMessage", "generate_overlay_ui",
    }
    for name in ("textMessage", "generate_overlay_ui"):
        assert native.allows(grammar, f"CALL {name}")
        assert not native.allows(grammar, f"CALL {name} field=1")
    examples = {
        "fireWeapons": {"action": "fire", "weaponType": "secondary", "duration": 2.5},
        "fireWeaponsBuggy": {"action": "fire", "weaponType": "primary", "duration": 0},
        "cycle_fire_group": {"fire_group": 2},
        "deploySRV": {"vehicle_number": 1},
        "managePowerDistribution": {"power_category": ["Weapons"], "pips": [4]},
        "npcOrder": {"orders": ["FocusTarget"]},
        "stationServices": {"service": ["refuel", "repair"]},
        "plotToTarget": {"system": "Sol"},
        "web_search_agent": {"query": "fuel scoop"},
        "remember_memories": {"query": "Gold"},
        "getVisuals": {"query": "pirates"},
    }
    for name, args in examples.items():
        cmd = runtime.codec.encode({"name": name, "arguments": args}, offered, runtime.codec.DEFAULT)
        assert native.allows(grammar, cmd), cmd
        assert runtime.codec.parse(cmd, offered, runtime.codec.DEFAULT)["arguments"] == args
    for cmd in ("CALL fireWeapons action=fire duration=45 weaponType=primary",
                "CALL deploySRV vehicle_number=0", "CALL cycle_fire_group unknown=2"):
        assert runtime.codec.parse(cmd, offered, runtime.codec.DEFAULT) is None


def test_native_recursive_roundtrips(runtime, native):
    codec = runtime.codec
    roundtrip(codec, native, offer("setTimer", {"minutes": typed("number"), "label": typed("string")}),
              {"minutes": 5.5, "label": "tea"})
    roundtrip(codec, native, offer("fraction", {"amount": typed("number")}), {"amount": 0.000001})
    fields = {
        "tags": typed("array", items=typed("string"), uniqueItems=True),
        "coords": typed("array", items=typed("number"), minItems=3, maxItems=3),
        "filter": typed("object", properties={"commodity": typed("string"), "max_price": typed("integer")},
                        required=["commodity"], additionalProperties=False),
        "rules": typed("array", items=typed("object", properties={"active": typed("boolean")},
                                           additionalProperties=False)),
        "nullable": typed(["string", "null"]),
        "option": {"anyOf": [typed("integer"), typed("string", pattern="^gold$")]},
        "switch": {"oneOf": [typed("integer"), typed("number", minimum=1)]},
        "weights": typed("object", additionalProperties=typed("number"), minProperties=1),
    }
    tool = offer("filterMarket", fields)
    args = {"tags": ["fuel", "scoop"], "coords": [1.5, -2.0, 3.25],
            "filter": {"commodity": "Gold", "max_price": 50000}, "rules": [{"active": True}],
            "nullable": None, "option": "gold", "switch": 0, "weights": {"mass": 4.5}}
    roundtrip(codec, native, tool, args)
    offered = codec.schemas([tool])
    for suffix in ('tags=["fuel","fuel"]', 'coords=[1,2]', 'switch=2', 'option="silver"',
                   'filter={"commodity":"Gold","commodity":"Silver"}',
                   'filter={"max_price":5,"commodity":"Gold"}',
                   'filter={"commodity":"Gold","undeclared":1}'):
        assert codec.parse("CALL filterMarket " + suffix, offered, codec.DEFAULT) is None
    top_map = offer("setWeights", {})
    top_map["function"]["parameters"]["additionalProperties"] = typed("number", multipleOf=0.25)
    roundtrip(codec, native, top_map, {"foo": 1.25, "bar": 1.5})
    assert codec.parse('CALL setWeights "foo"=1.3', codec.schemas([top_map]), codec.DEFAULT) is None
    top_map["function"]["parameters"]["additionalProperties"] = True
    roundtrip(codec, native, top_map, {"nested": [{"yes": True, "zero": [0]}]})


def test_policy_and_unsupported_schema(runtime):
    codec = runtime.codec
    timer = offer("unseenTimer", {"label": typed("string"), "minutes": typed("number")})
    offered = codec.schemas([timer])
    cmd = 'CALL unseenTimer label="tea" minutes=5.5'
    for policy in (codec.DEFAULT, codec.Policy({"unseenTimer"})):
        assert codec.parse(cmd, offered, policy)["arguments"] == {"label": "tea", "minutes": 5.5}
    for policy in (codec.Policy(set()), codec.Policy({"unseenTimer"}, blocked_open_tools={"unseenTimer"})):
        assert codec.parse(cmd, offered, policy) is None
        assert codec.parse("CALL unseenTimer", offered, policy) == "unseenTimer"
    cyclic = typed("object")
    cyclic["properties"] = {"self": cyclic}
    deep = typed("string")
    for _ in range(5):
        deep = typed("array", items=deep)
    for spec in (cyclic, deep, {"$ref": "#"}, {"not": typed("string")}, {"allOf": [typed("string")]}):
        tool = offer("unsupported", {"field": spec})
        assert codec.view("unsupported", codec.schemas([tool])["unsupported"]) is None
        assert "hint-only" in codec.prompt([tool], "request", [], codec.DEFAULT)
        assert '"unsupported"' in runtime.grammar.compile_grammar([tool], codec.DEFAULT)


def test_open_gates_cover_nested_json_and_converted_numbers(runtime):
    codec = runtime.codec
    tool = offer("testGate", {
        "duration": typed("number"), "fire_group": typed("integer"),
        "filter": typed("object", properties={"name": typed("string"), "tags": typed("array", items=typed("string"))},
                        additionalProperties=False),
        "flags": typed("array", items=typed("boolean")),
    })
    offered = codec.schemas([tool])
    gate = runtime.head.GateV3(offered)
    parts = (b"CALL", b" testGate duration=", b"2.5", b' filter={"name":"Sol: ',
             b'A, B","tags":["red \\"star\\""]}', b" fire_group=", b"2", b" flags=[true,false]")
    samples = []
    for part in parts:
        samples.append(SimpleNamespace(raw_logprob=-0.01))
        assert gate.abort_checker(part, samples) is None
    assert gate.open_token_counts == {"duration": 1, "filter": 2, "fire_group": 1}
    decision = codec.parse(b"".join(parts).decode(), offered, codec.DEFAULT)
    assert decision is not None
    assert gate.reject(decision, 'Use Sol: A, B and red "star" in group C for two and a half seconds') is None
    assert gate.reject(decision, "Use Sol: A, B in group C for two and a half seconds") == "nonverbatim_open_value"
