import sys
import numpy as np
from ioh import get_problem, logger, ProblemClass
import ES

def run_experiment(dim, instances= range(1,26)):
    ES.budget = 10000 * dim

    #log
    log = logger.Analyze(
            root= "data",
            folder_name= f"run_{dim}D",
            algorithm_name ="ES",
            algorithm_info ="EA prac part 2" )

    # main experiment loop
    for fid in range(1,25):
        for inst in instances:
            np.random.seed(10000*dim+100*fid+inst)
            problem= get_problem(fid, instance=inst, dimension=dim, problem_class=ProblemClass.BBOB)
            problem.attach_logger(log)
            ES.studentnumber1_studentnumber_2_ES(problem)
            problem.reset()
            problem.detach_logger()
        print(f"F{fid} {dim}D done", flush=True)
    log.close

if __name__ == "__main__":
    dims= [int(d) for d in sys.argv[1:]] or [2,5,20]
    for dim in dims:
        run_experiment(dim)
