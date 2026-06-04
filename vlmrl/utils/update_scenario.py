#!/usr/bin/env python3
"""
Utility to swap the active scenario <include> line in go2.xml.
Uses regex substitution to preserve MuJoCo-specific XML extensions.
"""
import re
import os
import argparse

# Matches active (non-commented) scenario include lines only.
# Does NOT match commented-out lines (e.g. <!-- <include file="./room/..."> -->)
# because comments include surrounding whitespace/text that this pattern won't appear in.
INCLUDE_PATTERN = re.compile(
    r'<include\s+file="\.\/scenarios\/[^"]+\/scene_room\.xml"\s*\/>'
)

def update_scenario_include(xml_path: str, scenario_id: str) -> str:
    xml_dir = os.path.dirname(os.path.abspath(xml_path))
    target_path = os.path.join(xml_dir, "scenarios", scenario_id, "scene_room.xml")
    if not os.path.exists(target_path):
        raise FileNotFoundError(
            f"Scenario XML not found: {target_path}"
        )
    
    with open(xml_path, 'r', encoding='utf-8') as f:
        content = f.read()

    match = INCLUDE_PATTERN.search(content)
    if match is None:
        raise ValueError(
            f"No active scenario include line found in {xml_path}. "
            "Expected pattern: <include file=\"./scenarios/.../scene_room.xml\" />"
        )
    original_include = match.group(0)

    new_include = f'<include file="./scenarios/{scenario_id}/scene_room.xml" />'

    new_content = INCLUDE_PATTERN.sub(new_include, content, count=1)

    with open(xml_path, 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    return original_include

def restore_scenario_include(xml_path: str, original_include: str) -> None:
    with open(xml_path, 'r', encoding='utf-8') as f:
        content = f.read()

    new_content = INCLUDE_PATTERN.sub(original_include, content, count=1)

    with open(xml_path, 'w', encoding='utf-8') as f:
        f.write(new_content)

def create_scenario_xml_copy(robot_xml_path: str, scenario_id: str, suffix: str) -> str:
    """
    Write a sibling copy of the robot XML (same directory) with the <include>
    line already pointing at scenario_id. Never mutates the source file.
    The copy's filename uses the robot XML's stem as a prefix, e.g.
    go2.xml -> go2_<suffix>.xml, g1.xml -> g1_<suffix>.xml.
    Returns the absolute path of the new file.
    Raises FileNotFoundError if the scenario scene_room.xml doesn't exist.
    Raises ValueError if no active include line is found in the source XML.
    """
    xml_dir = os.path.dirname(os.path.abspath(robot_xml_path))
    target_path = os.path.join(xml_dir, "scenarios", scenario_id, "scene_room.xml")
    if not os.path.exists(target_path):
        raise FileNotFoundError(f"Scenario XML not found: {target_path}")

    with open(robot_xml_path, 'r', encoding='utf-8') as f:
        content = f.read()

    match = INCLUDE_PATTERN.search(content)
    if match is None:
        raise ValueError(
            f"No active scenario include line found in {robot_xml_path}. "
            "Expected pattern: <include file=\"./scenarios/.../scene_room.xml\" />"
        )

    new_include = f'<include file="./scenarios/{scenario_id}/scene_room.xml" />'
    new_content = INCLUDE_PATTERN.sub(new_include, content, count=1)

    stem = os.path.splitext(os.path.basename(robot_xml_path))[0]
    copy_path = os.path.join(xml_dir, f"{stem}_{suffix}.xml")
    with open(copy_path, 'w', encoding='utf-8') as f:
        f.write(new_content)

    return copy_path


# Canonical robot-entry XML filenames that must never be deleted by
# remove_scenario_xml_copy. Add new robots here when porting the eval pipeline.
_PROTECTED_XML_BASENAMES = frozenset({"go2.xml", "g1.xml"})


def remove_scenario_xml_copy(copy_path: str) -> None:
    """
    Delete a copy created by create_scenario_xml_copy.
    Silently ignores FileNotFoundError (idempotent).
    Raises ValueError if copy_path resolves to one of the canonical
    robot-entry XMLs (safety guard).
    """
    resolved = os.path.abspath(copy_path)
    if os.path.basename(resolved) in _PROTECTED_XML_BASENAMES:
        raise ValueError(f"Refusing to delete canonical robot XML: {resolved}")
    try:
        os.remove(resolved)
    except FileNotFoundError:
        pass


def main():
    parser = argparse.ArgumentParser(
        description='Swap the active scenario include line in go2.xml'
    )
    parser.add_argument('--xml_path', type=str, required=True,
                        help='Path to go2.xml')
    parser.add_argument('--scenario_id', type=str, required=True,
                        help='Scenario ID to activate, e.g. C01, X07')
    args = parser.parse_args()

    if not os.path.exists(args.xml_path):
        raise FileNotFoundError(f"XML file not found: {args.xml_path}")

    old_include = update_scenario_include(args.xml_path, args.scenario_id)
    xml_dir = os.path.dirname(os.path.abspath(args.xml_path))
    print(f"Updated scenario include in: {args.xml_path}")
    print(f"  Old: {old_include}")
    print(f"  New: <include file=\"./scenarios/{args.scenario_id}/scene_room.xml\" />")


if __name__ == '__main__':
    main()