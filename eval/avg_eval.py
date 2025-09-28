import json



def main(path):
    score=0.0
    temporal_reasoning=0.0
    multi_hop=0.0
    open_domain=0.0
    single_hop=0.0
    for i in range(3):
        path_round=f"{path}/round{i}/locomo_grades.json"
        with open(path_round,'r',encoding="utf-8") as f:
            data=json.load(f)
            score+=data["metrics"]['llm_judge_score']
            temporal_reasoning+=data["category_scores"]["2"]["llm_judge_score"]
            multi_hop+=data["category_scores"]["1"]["llm_judge_score"]
            open_domain+=data["category_scores"]["3"]["llm_judge_score"]
            single_hop+=data["category_scores"]["4"]["llm_judge_score"]
        # print(data)
    print("llm_judge_score:"+str(score/3))
    print("multi hop:"+str(multi_hop/3))
    print("open domain:"+str(open_domain/3))
    print("single hop:"+str(single_hop/3))
    print("temporal reasoning:"+str(temporal_reasoning/3))

if __name__ == '__main__':
    path="/env/Projects/tqd/GEM/eval/result/best_result_32B_no_select"
    main(path)
