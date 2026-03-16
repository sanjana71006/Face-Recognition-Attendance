import sqlite3, os

db='db.sqlite3'
if not os.path.exists(db):
    print('db.sqlite3 not found')
else:
    conn=sqlite3.connect(db)
    cur=conn.cursor()
    try:
        cur.execute('SELECT id,name FROM app_employee')
        rows=cur.fetchall()
        print('Employees:')
        for r in rows:
            print(r)
    except Exception as e:
        print('Query failed:', e)
    conn.close()
