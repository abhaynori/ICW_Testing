import unittest
import json
from verified_tasks import generate,Task,PILOT_SEED,TRAIN_OFFSET,FAMILIES
from verify_task_answers import crosscheck


class Tests(unittest.TestCase):
    def test_independent(self):
        seen=set()
        for seed,n in [(PILOT_SEED,32),(TRAIN_OFFSET+42,48),(TRAIN_OFFSET+137,48)]:
            tasks=generate(seed,n)
            self.assertEqual(tasks,generate(seed,n))
            crosscheck(tasks)
            for f in FAMILIES:
                self.assertEqual(sum(t.family==f for t in tasks),n//4)
            for t in tasks:
                self.assertNotIn(t.query,seen)
                seen.add(t.query)
                self.assertEqual(t.check("Answer: "+t.render()),(False,False))
                self.assertEqual(t.check(t.render()+"\nMore text."),(False,False))

    def test_negative(self):
        for t in generate(PILOT_SEED,32):
            if t.family=="count":
                wrong=str(t.answer[0]+1)
                for bad in ("3.0","-1","00","١","1+2"):
                    self.assertFalse(t.check(bad)[0])
            elif t.family=="lookup":
                obj=dict(t.answer)
                first=next(iter(obj))
                obj[first]+=1
                wrong=json.dumps(obj)
                for val in (True,1.,None,"1",[],{}):
                    obj[first]=val
                    self.assertEqual(t.check(json.dumps(obj)),(False,False))
                self.assertFalse(t.check('{"'+first+'":0,'+t.render()[1:])[0])
            elif t.family=="bullets":
                wrong="\n".join(reversed(t.render().splitlines()))
                self.assertFalse(t.check(t.render()+"\n- Extra")[0])
            else:
                wrong=json.dumps(t.answer[::-1])
                self.assertFalse(t.check(json.dumps(t.answer[:-1]))[0])
            self.assertEqual(t.check(wrong),(True,False))

if __name__=="__main__":
    unittest.main()
