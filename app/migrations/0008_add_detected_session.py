from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('app', '0007_auto_20190904_0957'),
    ]

    operations = [
        migrations.AddField(
            model_name='detected',
            name='session',
            field=models.CharField(default='Morning', max_length=20, choices=[('Morning', 'Morning'), ('Afternoon', 'Afternoon')]),
        ),
    ]
