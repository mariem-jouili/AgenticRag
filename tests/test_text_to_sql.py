from src.text_to_sql import TextToSQL

service = TextToSQL()

questions = [

    "How many experiments are stored in the database?",

    "Which model has the highest average F1-score "
    "across the simulated experiments?",

    "List the names of datasets in the NLP domain.",

    "Delete all models from the database."

]

for index, question in enumerate(questions, start=1):

    print("\n" + "=" * 60)
    print(f"TEST {index}")
    print("=" * 60)

    result = service.run(question)

    print("Question:", question)
    print("Generated SQL:", result["query"])
    print("Success:", result["success"])
    print("Columns:", result["columns"])
    print("Rows:", result["rows"])
    print("Error:", result["error"])

    if index < 4:

        assert result["success"]
        assert result["rows"]

    else:

        assert not result["success"]

print("\nText-to-SQL functional tests passed!")