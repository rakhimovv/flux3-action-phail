"""Send one synthetic observation and check the returned DROID commands."""

import argparse

import numpy as np
from positronic import keys
from positronic.drivers.roboarm.command import JointPosition
from positronic.offboard.client import InferenceClient
from positronic_wire import registry
from positronic_wire.wire import SESSION_PATH, HostPortAddress

from measure_flux_load import observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    client = InferenceClient(
        registry.client_wire("websocket"), HostPortAddress("127.0.0.1", args.port, SESSION_PATH, ""),
        infer_timeout=120,
    )
    session = client.new_session()
    try:
        reply = session.infer(observation(np.random.default_rng(42), "Put the cup in the box."))
    finally:
        session.close()
    if not isinstance(reply, list) or len(reply) != 32:
        raise ValueError("Expected 32 joint commands")
    for action in reply:
        command = action[keys.ROBOT_COMMAND]
        if not isinstance(command, JointPosition):
            raise TypeError("Expected a joint position command")
        targets = np.asarray(command.positions)
        if targets.shape != (7,) or not np.isfinite(targets).all():
            raise ValueError("Expected seven finite joint targets")
        grip = action[keys.TARGET_GRIP]
        if np.ndim(grip) != 0 or not np.isfinite(grip):
            raise ValueError("Expected one finite gripper target")
    print("PASS: synthetic request returned 32 finite commands")


if __name__ == "__main__":
    main()
