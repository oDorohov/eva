"""Минимальная проверка: как MuJoCo парсит range шарнира."""
import mujoco

BODY = ('<body name="b">'
        '<geom type="box" size="0.1 0.1 0.1" mass="1"/>'
        '<joint name="j" type="hinge" limited="true" range="-1 1"/>'
        '</body>')

xml1 = f'<mujoco><worldbody>{BODY}</worldbody></mujoco>'
m1 = mujoco.MjModel.from_xml_string(xml1)
print("no compiler, range '-1 1' ->", m1.jnt_range[0])

xml2 = ('<mujoco><compiler angle="radian"/><worldbody>'
        + BODY + '</worldbody></mujoco>')
m2 = mujoco.MjModel.from_xml_string(xml2)
print("compiler radian, range '-1 1' ->", m2.jnt_range[0])