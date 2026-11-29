from lerobot.datasets.robotwin_federated_dataset import (
    ROBOTWIN_ROBOFL_CLIENT_TASKS,
    ROBOTWIN_ROBOFL_SERVER_TASKS,
    ROBOTWIN_TASKS,
    validate_robofl_manifest,
)


def test_robofl_manifest_covers_each_task_once():
    validate_robofl_manifest()

    client_tasks = [
        task
        for tasks in ROBOTWIN_ROBOFL_CLIENT_TASKS.values()
        for task in tasks
    ]
    all_tasks = client_tasks + list(ROBOTWIN_ROBOFL_SERVER_TASKS)

    assert len(ROBOTWIN_ROBOFL_CLIENT_TASKS) == 8
    assert len(client_tasks) == 43
    assert len(ROBOTWIN_ROBOFL_SERVER_TASKS) == 7
    assert len(all_tasks) == len(set(all_tasks)) == len(ROBOTWIN_TASKS)
    assert set(all_tasks) == set(ROBOTWIN_TASKS)


def test_robofl_server_tasks_are_disjoint_from_clients():
    client_tasks = {
        task
        for tasks in ROBOTWIN_ROBOFL_CLIENT_TASKS.values()
        for task in tasks
    }
    server_tasks = set(ROBOTWIN_ROBOFL_SERVER_TASKS)

    assert client_tasks.isdisjoint(server_tasks)
