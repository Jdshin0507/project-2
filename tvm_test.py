import json
import tvm
import numpy as np
from torch.export import load
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program

class utilities():
    def __init__(
            self,
        )->None:
            None

    def input_program(
        self,
        path
    ):
        program = load(path)
        mod = from_exported_program(
            program,
            keep_params_as_input=True,
            unwrap_unit_return_tuple=True,
        )
        mod, params = relax.frontend.detach_params(mod)
        mod_tir = relax.transform.LegalizeOps()(mod)
        return mod_tir

    def split(
        self,
        schedule,
        loop,
        factor
    ):
        schedule.split(loop, factors=factor)

    def fuse(
        self,
        schedule,
        loop_1,
        loop_2
    ):
        schedule.fuse(loop_1, loop_2)

    def vectorization(
        self,
        schedule,
        loop,
        factor
    ):
        try:
            splitted = schedule.split(loop, factors=[factor, None])
            schedule.vectorize(splitted[1])
        except:
            None

    #implement later
    def reorder(
        self,
        schedule,
        loop_ordering
    ):
        schedule.reorder(*loop_ordering)

    def unroll(
            self,
            schedule,
            loop,
            depth
        ):
            try:
                splitted = schedule.split(loop, factors=[None, depth])
                schedule.unroll(splitted[1])
            except:
                None

    def parallel(
        self,
        schedule,
        loop
    ):
        try:
            schedule.parallel(loop)
        except:
            None

    def compile_and_test(
        self,
        schedule,
        input_1,
        input_2,
        device,
        input_location
    ):
        try:
            compiled = tvm.compile(schedule.mod, device)
            vm = relax.VirtualMachine(compiled, input_location)
            timer = vm.time_evaluator("main", input_location)
            result = timer(input_1, input_2)
            return result
        except:
            return None

class test_module():
    def __init__(
        self,
    )->None:
        self.info = []

    def data_collect(
        self,
        schedule,
        info
    ):
        print(info)
        utl = utilities()
        outcome = utl.compile_and_test(schedule, tvm.runtime.tensor(np.random.rand(info[0][0],info[0][1]).astype(np.float32), tvm.cpu(0)),
                                       tvm.runtime.tensor(np.random.rand(info[0][1],info[0][2]).astype(np.float32), tvm.cpu(0)), "llvm", tvm.cpu(0))
        if outcome != None:
            current = {"outcome": outcome.mean, "tvm information": info}
            print(outcome.mean)
            self.info.append(current)
        else:
            print("no outcome")


    def parallel(
        self,
        schedule,
        info,
        run
    ):
        if run:
            utl = utilities()
            loops = schedule.get_loops(schedule.get_sblock("matmul", func_name="matmul"))
            for i in range(len(loops)):
                current = schedule.copy()
                to_edit = current.get_loops(current.get_sblock("matmul", func_name="matmul"))
                utl.parallel(current, to_edit[i])
                self.data_collect(current, [info[0], info[1], info[2], info[3], [i]])
                i += 1
        else:
            self.data_collect(schedule, [info[0], info[1], info[2], info[3], [-1]])

    def unroll(
        self,
        schedule,
        info,
        run
    ):
        if run:
            utl = utilities()
            loops = schedule.get_loops(schedule.get_sblock("matmul", func_name="matmul"))
            largest = max(info[0])
            for i in range(len(loops)):
                j = 0
                while 2**j < largest:
                    current = schedule.copy()
                    to_edit = current.get_loops(current.get_sblock("matmul", func_name="matmul"))
                    utl.unroll(current, to_edit[i], 2**j)
                    self.parallel(current, [info[0], info[1], info[2], [i, 2**j]], True)
                    self.parallel(current, [info[0], info[1], info[2], [i, 2**j]], False)
                    j += 1
        else:
            self.parallel(schedule, [info[0], info[1], info[2], [-1, -1]], True)
            self.parallel(schedule, [info[0], info[1], info[2], [-1, -1]], False)

    def vectorization(
        self,
        schedule,
        info,
        run
    ):
        if run:
            utl = utilities()
            loops = schedule.get_loops(schedule.get_sblock("matmul", func_name="matmul"))
            largest = max(info[0])
            for i in range(len(loops)):
                j = 0
                while 2**j < largest:
                    current = schedule.copy()
                    to_edit = current.get_loops(current.get_sblock("matmul", func_name="matmul"))
                    utl.vectorization(current, to_edit[i], 2**j)
                    self.unroll(current, [info[0], info[1], [i, 2**j]], True)
                    self.unroll(current, [info[0], info[1], [i, 2**j]], False)
                    j += 1
        else:
            self.unroll(schedule, [info[0], info[1], [-1, -1]], True)
            self.unroll(schedule, [info[0], info[1], [-1, -1]], False)

                

    def fuse(
        self,
        schedule,
        run,
        info
    ):
        utl = utilities()
        if run:
            loops = schedule.get_loops(schedule.get_sblock("matmul", func_name="matmul"))
            i = 0
            while i < len(loops) - 1:
                current = schedule.copy()
                to_edit = current.get_loops(current.get_sblock("matmul", func_name="matmul"))
                utl.fuse(current, to_edit[i], to_edit[i+1])
                self.vectorization(current, [info[0], [i, i + 1]], True)
                self.vectorization(current, [info[0], [i, i + 1]], False)
                i += 1
        else:
            self.vectorization(schedule, [info[0], [-1, -1]], True) 
            self.vectorization(schedule, [info[0], [-1, -1]], False) 

    def split(
        self,
        schedule,
        I,
        J, 
        K,
    ):
        utl = utilities()
        i = 0
        il = 0
        while i < I:
            j = 0
            jl = 0
            while j < J:
                k = 0
                kl = 0
                while k < K:
                    current = schedule.copy()
                    loops = current.get_loops(current.get_sblock("matmul", func_name="matmul"))
                    if i != 0:
                        utl.split(current, loops[0], [None, i])
                    if j != 0:
                        utl.split(current, loops[2], [None, j])
                    if k != 0:
                        utl.split(current, loops[1], [None, k])
                    self.fuse(current, True, [[I, J, K, i,j,k]])
                    self.fuse(current, False, [[I, J, K, i,j,k]])
                    with open("results1.json", "w") as f:
                        json.dump(self.info, f)
                    k = 2 ** kl
                    kl += 1
                j = 2 ** jl
                jl += 1
            i = 2 ** il
            il += 1

    def run(
        self,
        file_list,
        IJK_list
    ):
        utl = utilities()
        for f in range(len(file_list)):
            print(f"running file {file_list[f]}")
            program = utl.input_program(file_list[f])
            schedule = tvm.s_tir.Schedule(program)
            self.split(schedule, IJK_list[f][0], IJK_list[f][1], IJK_list[f][2])


tm = test_module()
files = [
    "(2, 2, 2)_matmul.pt2"
]
size = [
    (2,2,2)
]
tm.run(files, size)
